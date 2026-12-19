#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/state_codec.h"

// The codes the decode fold stores of a state (state_code_pair), for the state
// codec's test: simdgroup `group` holds two blocks from block 2 `group` on, as
// the fold's hold two rows of a head's state, and stores their codes at the
// same offsets and their scales at `scales_at` past the codes, the codec's
// layout; State is the running state's cell. Compiled with the production
// flags: the decode kernels build with fast math, under which max() may drop a
// NaN.
template <class State>
inline void splash_test_state_code_pair(device const float *values, device char *codes, constant uint &scales_at,
                                        uint group, uint lane) {
  const sgmatrix::Lane at = sgmatrix::lane_map(lane);
  const uint block = 2 * group + at.fm / 4, column = 8 * (at.fm % 4) + at.fn;
  const uint first = block * SPLASH_STATE_CODEC_BLOCK + column;
  state_code_pair<State>(float2(values[first], values[first + 1]), codes + first,
                         reinterpret_cast<device bfloat *>(codes + scales_at) + block, column == 0);
}

#define TEST_STATE_CODE_PAIR(Name, State)                                                                     \
  kernel void Name(device const float *values [[buffer(0)]], device char *codes [[buffer(1)]],               \
                   constant uint &scales_at [[buffer(2)]], uint group [[threadgroup_position_in_grid]],      \
                   uint lane [[thread_index_in_simdgroup]]) {                                                \
    splash_test_state_code_pair<State>(values, codes, scales_at, group, lane);                              \
  }
TEST_STATE_CODE_PAIR(test_state_code_pair_f32, float)
TEST_STATE_CODE_PAIR(test_state_code_pair_bf16, bfloat)
#undef TEST_STATE_CODE_PAIR
