#pragma once

// The Vulkan backend's check commands (metal/VulkanChecks.cpp): startup
// dispatches each `vulkan-*` command to one of these, and each runs a SPIR-V
// module's dispatch against a host-computed reference. Linux builds alone
// define them.
namespace splash {

int checkVulkan(int argc, char **argv);
int checkVulkanMatmul(int argc, char **argv);
int checkVulkanGguf(int argc, char **argv);
int checkVulkanMoe(int argc, char **argv);
int checkVulkanGdn(int argc, char **argv);
int checkVulkanSparse(int argc, char **argv);
int checkVulkanSparseQ8(int argc, char **argv);
int checkVulkanTree(int argc, char **argv);
int checkVulkanMoeM8(int argc, char **argv);
int checkVulkanSubmits(int argc, char **argv);
int checkVulkanIndexer(int argc, char **argv);
int checkVulkanRms(int argc, char **argv);
int checkVulkanSilu(int argc, char **argv);
int checkVulkanRope(int argc, char **argv);
int checkVulkanAttention(int argc, char **argv);
int checkVulkanBlock(int argc, char **argv);

} // namespace splash
