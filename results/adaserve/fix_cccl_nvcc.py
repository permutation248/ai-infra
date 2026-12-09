from pathlib import Path
p=Path('/root/autodl-tmp/ai-infra/repos/AdaServe-Artifact-Evaluation/adaserve/CMakeLists.txt')
s=p.read_text();old='  list(PREPEND FLEXFLOW_INCLUDE_DIRS\n';assert s.count(old)==1
s=s.replace(old,'''  # FindCUDA puts CUDA_INCLUDE_DIRS before target include directories; put
  # these two consistent CCCL paths in nvcc flags as well, ahead of that list.
  list(APPEND FF_NVCC_FLAGS
    -I${CMAKE_CURRENT_SOURCE_DIR}/deps/raft/cpp/build/install/include/rapids/libcudacxx
    -I${CMAKE_CURRENT_SOURCE_DIR}/deps/raft/cpp/build/install/include/rapids)
'''+old);p.write_text(s)
