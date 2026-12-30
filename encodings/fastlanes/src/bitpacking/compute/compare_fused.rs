// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Fused compare kernel for [`BitPackedArray`] against a constant.
//!
//! Where [`super::stream_predicate`] unpacks a full 1024-element FastLanes block into a scratch
//! buffer and *then* folds a predicate over it, this path hands the comparison down into the
//! FastLanes [`BitPackingCompare::unchecked_unpack_cmp`] kernel, which compares each value against
//! the constant *as it is unpacked*, accumulating the boolean results straight into a 1024-bit
//! mask (`[u64; 16]`) in transposed FastLanes lane order - one register-resident word per lane, no
//! `[bool; 1024]` or `[T; 1024]` scratch. A single SIMD [`untranspose_bits`] per block then rotates
//! that mask into logical row order.
//!
//! The packed blocks are walked through the regular [`crate::unpack_iter::BitUnpackedChunks`]
//! iterator (via [`crate::unpack_iter::BitUnpackedChunks::for_each_packed_chunk`]) rather than a
//! bespoke chunk loop, so chunk sizing and bounds live in one place.
//!
//! Slicing is handled by working in *padded* coordinates: bit `offset + i` holds element `i`. The
//! output buffer is over-allocated to whole 1024-bit blocks, so every block - the sliced first
//! block, the body, and the trailing partial - untransposes straight into a 64-bit-word-aligned
//! slot with no per-block temporary and only one shared scratch `[u64; 16]`. The leading `offset`
//! garbage rows are represented as the final [`BitBuffer`] bit offset, which naturally handles
//! sub-byte slices without copy-aligning. Inline patches are spliced in afterwards by overwriting
//! the bits at the patched indices with `cmp(patch_value, rhs)`.
//!
//! [`BitPackedArray`]: crate::BitPackedArray
//! [`BitBuffer`]: vortex_buffer::BitBuffer

use fastlanes::BitPacking;
use fastlanes::BitPackingCompare;
use fastlanes::FastLanesComparable;
use fastlanes::untranspose_bits;
use num_traits::AsPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PhysicalPType;
use vortex_array::match_each_unsigned_integer_ptype;
use vortex_buffer::BitBufferMut;
use vortex_buffer::BufferMut;
use vortex_buffer::bitmap_words_into_bytes;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use super::stream_predicate::stream_predicate;
use crate::BitPacked;
use crate::BitPackedArrayExt;
use crate::unpack_iter::BitPacked as BitPackedIter;

const CHUNK_SIZE: usize = 1024;
const U64_BITS: usize = u64::BITS as usize;
/// `u64` words spanning one FastLanes block (1024 bits / 64).
const WORDS_PER_CHUNK: usize = CHUNK_SIZE / U64_BITS;

/// Compare the unpacked values of a [`BitPackedArray`] against `rhs` using the fused FastLanes
/// `unpack_cmp` kernel, producing a [`BoolArray`].
///
/// `cmp(value, rhs) ^ invert` defines the predicate, including for patches and empty payloads.
///
/// [`BitPackedArray`]: crate::BitPackedArray
pub(super) fn stream_compare_fused<T, F>(
    array: ArrayView<'_, BitPacked>,
    rhs: T,
    nullability: Nullability,
    cmp: F,
    invert: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef>
where
    T: NativePType
        + BitPackedIter
        + FastLanesComparable<Bitpacked = <T as PhysicalPType>::Physical>,
    <T as PhysicalPType>::Physical: BitPacking + NativePType + BitPackingCompare,
    F: Fn(T, T) -> bool + Copy,
{
    let len = array.len();
    let bit_width = array.bit_width() as usize;
    let offset = array.offset() as usize;

    // A degenerate width has no packed payload for the fused kernel to consume; defer to the scalar
    // streaming predicate, which handles every layout (including the empty array).
    if len == 0 || bit_width == 0 {
        return stream_predicate::<T, _>(array, nullability, move |v| cmp(v, rhs) ^ invert, ctx);
    }

    // Over-allocate to whole 1024-bit blocks in padded coordinates so every block - including the
    // trailing partial - has room for a full untranspose at a 64-bit-word-aligned offset.
    let num_chunks = (offset + len).div_ceil(CHUNK_SIZE);
    let mut words: BufferMut<u64> = BufferMut::zeroed(num_chunks * WORDS_PER_CHUNK);

    let chunks = array.unpacked_chunks::<T>()?;
    {
        let words = words.as_mut_slice();
        let mut transposed = [0u64; WORDS_PER_CHUNK];
        chunks.for_each_packed_chunk(|packed_chunk, range| {
            // Block starts are always 1024-aligned (padded coords), so the slot is a full block.
            let out = words[range.start / U64_BITS..]
                .first_chunk_mut::<WORDS_PER_CHUNK>()
                .vortex_expect("over-allocated buffer holds a full block per chunk");
            // SAFETY: `packed_chunk` holds exactly `128 * bit_width / size_of::<U>()` packed
            // elements and `bit_width <= U::T`, satisfying `unchecked_unpack_cmp`'s contract. The
            // kernel assigns every word in `transposed`, so its previous contents are irrelevant.
            unsafe {
                <<T as PhysicalPType>::Physical as BitPackingCompare>::unchecked_unpack_cmp::<T, _>(
                    bit_width,
                    packed_chunk,
                    &mut transposed,
                    cmp,
                    rhs,
                );
            }
            // `unchecked_unpack_cmp` fills one lane word of the *physical* width per lane at
            // the value level (LSB-first bit positions), while `untranspose_bits` permutes
            // their memory bytes assuming little-endian layout. On big-endian hosts, present
            // each lane word's bytes little-endian at the physical width, and read the
            // byte-scattered output back as native u64 bitmap words afterwards.
            #[cfg(target_endian = "big")]
            lane_words_to_le(
                &mut transposed,
                size_of::<<T as PhysicalPType>::Physical>(),
            );
            untranspose_bits::<<T as PhysicalPType>::Physical>(&transposed, out);
            #[cfg(target_endian = "big")]
            out.iter_mut().for_each(|w| *w = w.swap_bytes());
            if invert {
                out.iter_mut().for_each(|w| *w = !*w);
            }
        });
    }

    let mut bits = BitBufferMut::from_buffer(bitmap_words_into_bytes(words), offset, len);

    // Patched indices hold placeholder packed values, so their fused result is meaningless;
    // overwrite each with the comparison against the real patch value.
    // TODO(joe): apply patches per `packed_chunked`.
    if let Some(p) = array.patches() {
        let p_idx = p.indices().clone().execute::<PrimitiveArray>(ctx)?;
        // TODO(joe): push down cmp??
        let p_val = p.values().clone().execute::<PrimitiveArray>(ctx)?;
        let p_off = p.offset();
        match_each_unsigned_integer_ptype!(p_idx.ptype(), |I| {
            let indices = p_idx.as_slice::<I>();
            let values = p_val.as_slice::<T>();
            for (&global, &value) in indices.iter().zip(values) {
                let global: usize = global.as_();
                let idx = global - p_off;
                bits.set_to(idx, cmp(value, rhs) ^ invert)
            }
        });
    }

    let validity = array.validity()?.union_nullability(nullability);
    Ok(BoolArray::new(bits.freeze(), validity).into_array())
}

/// Reverse the bytes of each `lane_bytes`-wide lane word in place, converting the natively
/// stored comparison mask into the little-endian byte layout `untranspose_bits` permutes.
#[cfg(target_endian = "big")]
fn lane_words_to_le(words: &mut [u64; 16], lane_bytes: usize) {
    const LOW_BYTES: u64 = 0x00FF_00FF_00FF_00FF;
    const LOW_HALVES: u64 = 0x0000_FFFF_0000_FFFF;
    for w in words.iter_mut() {
        let v = *w;
        *w = match lane_bytes {
            1 => v,
            2 => ((v & LOW_BYTES) << 8) | ((v >> 8) & LOW_BYTES),
            4 => {
                let v = ((v & LOW_BYTES) << 8) | ((v >> 8) & LOW_BYTES);
                ((v & LOW_HALVES) << 16) | ((v >> 16) & LOW_HALVES)
            }
            8 => v.swap_bytes(),
            _ => unreachable!("lane width is 1, 2, 4, or 8 bytes"),
        };
    }
}
