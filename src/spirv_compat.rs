use std::collections::{HashMap, HashSet};

use spirv::{Decoration, LoopControl, MemorySemantics, Op, StorageClass};

use crate::{Error, Result};

/// Remove explicit layout decorations emitted by Naga on workgroup-only aggregates.
/// The same decorations remain mandatory on types reachable from buffer blocks.
pub(crate) fn fix_workgroup_layout(words: &mut Vec<u32>) -> Result<()> {
    let mut types = HashMap::new();
    let mut shared = Vec::new();
    let mut blocks = Vec::new();
    for (op, args) in instructions(words) {
        if op == Op::TypePointer as u32 {
            match StorageClass::from_u32(args[1]) {
                Some(StorageClass::Workgroup) => shared.push(args[2]),
                Some(
                    StorageClass::StorageBuffer
                    | StorageClass::Uniform
                    | StorageClass::PushConstant,
                ) => {
                    blocks.push(args[2]);
                }
                _ => {}
            }
        } else if op == Op::TypeStruct as u32 {
            types.insert(args[0], &args[1..]);
        } else if op == Op::TypeArray as u32 || op == Op::TypeRuntimeArray as u32 {
            types.insert(args[0], &args[1..2]);
        }
    }
    if shared.is_empty() {
        return Ok(());
    }
    let shared = aggregate_types(shared, &types);
    let blocks = aggregate_types(blocks, &types);
    let mut input = 5;
    let mut output = 5;
    while input < words.len() {
        let size = (words[input] >> 16) as usize;
        let op = words[input] & 0xffff;
        let args = &words[input + 1..input + size];
        let layout = if op == Op::Decorate as u32 {
            args[1] == Decoration::ArrayStride as u32
        } else if op == Op::MemberDecorate as u32 {
            matches!(
                Decoration::from_u32(args[2]),
                Some(
                    Decoration::Offset
                        | Decoration::MatrixStride
                        | Decoration::RowMajor
                        | Decoration::ColMajor
                )
            )
        } else {
            false
        };
        if layout && shared.contains(&args[0]) {
            if blocks.contains(&args[0]) {
                return Err(Error::Validation(
                    "use distinct aggregate types for storage buffers and workgroup memory, such as a runtime-sized storage array".into(),
                ));
            }
        } else {
            words.copy_within(input..input + size, output);
            output += size;
        }
        input += size;
    }
    words.truncate(output);
    Ok(())
}

fn instructions(words: &[u32]) -> impl Iterator<Item = (u32, &[u32])> {
    let mut rest = &words[5..];
    std::iter::from_fn(move || {
        let header = *rest.first()?;
        let (instruction, tail) = rest.split_at((header >> 16) as usize);
        rest = tail;
        Some((header & 0xffff, &instruction[1..]))
    })
}

/// Hint unrolling for the fixed-size K tile, keeping the outer matrix loop compact.
pub(crate) fn unroll_gemm_inner_loop(words: &mut [u32]) {
    let mut offset = 5;
    let mut count = 0;
    let mut inner = 0;
    for (op, args) in instructions(words) {
        if op == Op::LoopMerge as u32 && args.len() == 3 && args[2] == 0 {
            count += 1;
            inner = offset + 3;
        }
        offset += args.len() + 1;
    }
    if count == 2 {
        words[inner] = LoopControl::UNROLL.bits();
    }
}

fn aggregate_types(mut pending: Vec<u32>, types: &HashMap<u32, &[u32]>) -> HashSet<u32> {
    let mut used = HashSet::new();
    while let Some(ty) = pending.pop() {
        if let Some(elements) = types.get(&ty)
            && used.insert(ty)
        {
            pending.extend_from_slice(elements);
        }
    }
    used
}

/// WGSL atomics are relaxed. Vulkan expresses that order without storage-class bits.
pub(crate) fn fix_atomic_ordering(words: &mut Vec<u32>) {
    let class_bits = (MemorySemantics::UNIFORM_MEMORY
        | MemorySemantics::WORKGROUP_MEMORY
        | MemorySemantics::IMAGE_MEMORY
        | MemorySemantics::OUTPUT_MEMORY)
        .bits();
    let mut relaxed = HashMap::new();
    let mut zeros = HashMap::new();
    let mut insert_at = words.len();
    let mut offset = 5;
    let mut edits = Vec::new();
    for (op, args) in instructions(words) {
        match Op::from_u32(op) {
            Some(Op::Constant) if args.len() == 3 => {
                let [ty, id, value] = [args[0], args[1], args[2]];
                if value == 0 {
                    zeros.insert(ty, id);
                } else if value & !class_bits == 0 {
                    relaxed.insert(id, ty);
                }
            }
            Some(Op::Function) => insert_at = insert_at.min(offset),
            other => {
                let positions: &[usize] = match other {
                    Some(Op::AtomicStore | Op::AtomicFlagClear) => &[2],
                    Some(Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak) => &[4, 5],
                    Some(
                        Op::AtomicLoad
                        | Op::AtomicExchange
                        | Op::AtomicIIncrement
                        | Op::AtomicIDecrement
                        | Op::AtomicIAdd
                        | Op::AtomicISub
                        | Op::AtomicSMin
                        | Op::AtomicUMin
                        | Op::AtomicSMax
                        | Op::AtomicUMax
                        | Op::AtomicAnd
                        | Op::AtomicOr
                        | Op::AtomicXor
                        | Op::AtomicFlagTestAndSet
                        | Op::AtomicFAddEXT
                        | Op::AtomicFMinEXT
                        | Op::AtomicFMaxEXT,
                    ) => &[4],
                    _ => &[],
                };
                for &index in positions {
                    if let Some(&ty) = relaxed.get(&args[index]) {
                        edits.push((offset + 1 + index, ty));
                    }
                }
            }
        }
        offset += args.len() + 1;
    }
    let mut declarations = Vec::new();
    for (index, ty) in edits {
        let zero = *zeros.entry(ty).or_insert_with(|| {
            let id = words[3];
            words[3] += 1;
            declarations.extend([(4 << 16) | Op::Constant as u32, ty, id, 0]);
            id
        });
        words[index] = zero;
    }
    words.splice(insert_at..insert_at, declarations);
}
