#include "metal/abi/KernelABI.h"

// One thread per copied value (ops::RowCopy).
kernel void copy_rows_bf16(device const bfloat *source [[buffer(0)]],
                           device bfloat *destination [[buffer(1)]],
                           constant RowCopyParams &p [[buffer(2)]],
                           uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, column = index % p.width;
  destination[ulong(p.destination_row + row) * p.destination_stride +
              p.destination_column + column] =
      source[ulong(p.source_row + row) * p.source_stride + p.source_column +
             column];
}

// 功能：向量化（每次 8 个 bf16 / 16 字节）将分组主序 [groups][group_row_stride][group_width]
//      的前 rows 行单次拼装为行主序 [rows][groups * group_width]。
// 参数：source 分组主序输入；destination 行主序输出；p 形状参数；index 网格线程下标。
// 返回值：无。
kernel void join_groups_bf16_vec8(device const uint4 *source [[buffer(0)]],
                                  device uint4 *destination [[buffer(1)]],
                                  constant JoinGroupsParams &p [[buffer(2)]],
                                  uint index [[thread_position_in_grid]]) {
  const uint vec_width = p.group_width >> 3;
  const uint joined_vec_width = p.groups * vec_width;
  if (index >= p.rows * joined_vec_width)
    return;
  const uint row = index / joined_vec_width;
  const uint col = index - row * joined_vec_width;
  const uint group = col / vec_width;
  const uint c = col - group * vec_width;
  destination[index] =
      source[(ulong(group) * p.group_row_stride + row) * vec_width + c];
}

// 功能：标量回退路径，将分组主序 [groups][group_row_stride][group_width] 的前 rows 行
//      单次拼装为行主序 [rows][groups * group_width]。
// 参数：source 分组主序输入；destination 行主序输出；p 形状参数；index 网格线程下标。
// 返回值：无。
kernel void join_groups_bf16(device const bfloat *source [[buffer(0)]],
                             device bfloat *destination [[buffer(1)]],
                             constant JoinGroupsParams &p [[buffer(2)]],
                             uint index [[thread_position_in_grid]]) {
  const uint joined_width = p.groups * p.group_width;
  if (index >= p.rows * joined_width)
    return;
  const uint row = index / joined_width;
  const uint col = index - row * joined_width;
  const uint group = col / p.group_width;
  const uint c = col - group * p.group_width;
  destination[index] =
      source[(ulong(group) * p.group_row_stride + row) * p.group_width + c];
}
