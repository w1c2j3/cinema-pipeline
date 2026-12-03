cmake_minimum_required(VERSION 3.20)
project(cinema_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CINEMA_BACKEND "MOCK" CACHE STRING "Compile-time inference backend: MOCK, CUDA, or ROCM")
set_property(CACHE CINEMA_BACKEND PROPERTY STRINGS MOCK CUDA ROCM)

find_package(Threads REQUIRED)
find_package(Protobuf REQUIRED)

set(PROTO_FILE "${CMAKE_CURRENT_SOURCE_DIR}/proto/cinema_engine.proto")
set(PROTO_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${PROTO_GEN_DIR}")

set(PROTO_SRCS "${PROTO_GEN_DIR}/cinema_engine.pb.cc")
set(PROTO_HDRS "${PROTO_GEN_DIR}/cinema_engine.pb.h")

add_custom_command(
  OUTPUT "${PROTO_SRCS}" "${PROTO_HDRS}"
  COMMAND "${Protobuf_PROTOC_EXECUTABLE}"
          --cpp_out="${PROTO_GEN_DIR}"
          -I "${CMAKE_CURRENT_SOURCE_DIR}/proto"
          "${PROTO_FILE}"
  DEPENDS "${PROTO_FILE}"
  COMMENT "Generating C++ Protobuf sources from cinema_engine.proto"
)

set(BACKEND_SOURCES src/backends/mock_backend.cpp)
set(BACKEND_LIBS "")
set(BACKEND_DEF CINEMA_BACKEND_MOCK)

if(CINEMA_BACKEND STREQUAL "CUDA")
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "120")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(BACKEND_SOURCES src/backends/cuda_backend.cpp src/backends/cuda_kernels.cu)
  set(BACKEND_LIBS CUDA::cudart)
  set(BACKEND_DEF CINEMA_BACKEND_CUDA)
elseif(CINEMA_BACKEND STREQUAL "ROCM")
  find_package(hip REQUIRED)
  set(BACKEND_SOURCES src/backends/rocm_backend.cpp)
  set(BACKEND_LIBS hip::host)
  set(BACKEND_DEF CINEMA_BACKEND_ROCM)
elseif(NOT CINEMA_BACKEND STREQUAL "MOCK")
  message(FATAL_ERROR "Unsupported CINEMA_BACKEND='${CINEMA_BACKEND}'. Use MOCK, CUDA, or ROCM.")
endif()

add_library(cinema_engine_core STATIC
  "${PROTO_SRCS}"
  "${PROTO_HDRS}"
  src/shm_buffer.cpp
  ${BACKEND_SOURCES}
)

target_include_directories(cinema_engine_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${PROTO_GEN_DIR}"
  "${Protobuf_INCLUDE_DIRS}"
)

target_compile_definitions(cinema_engine_core PUBLIC ${BACKEND_DEF}=1)
target_link_libraries(cinema_engine_core PUBLIC
  protobuf::libprotobuf
  Threads::Threads
  rt
  ${BACKEND_LIBS}
)

add_executable(cinema_engine_server src/ipc_server.cpp)
target_link_libraries(cinema_engine_server PRIVATE cinema_engine_core)

add_executable(cinema_engine_cli src/cli_client.cpp)
target_link_libraries(cinema_engine_cli PRIVATE cinema_engine_core)
