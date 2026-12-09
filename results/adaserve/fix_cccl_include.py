from pathlib import Path
p=Path('/root/autodl-tmp/ai-infra/repos/AdaServe-Artifact-Evaluation/adaserve/CMakeLists.txt')
s=p.read_text();old='  find_package(raft)\n';assert s.count(old)==1
s=s.replace(old,old+'''  # Keep the RAFT-provided CCCL headers consistent; CUDA 12.1's bundled
  # libcudacxx must not shadow the newer CCCL version required by RAFT 24.10.
  list(PREPEND FLEXFLOW_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/raft/cpp/build/install/include/rapids/libcudacxx
    ${CMAKE_CURRENT_SOURCE_DIR}/deps/raft/cpp/build/install/include/rapids)
''');p.write_text(s)
