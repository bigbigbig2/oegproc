cmake_minimum_required(VERSION 3.15)
project(oegproc_kernel VERSION 4.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(oegproc_kernel SHARED csrc/oegproc_kernel.c)
target_include_directories(oegproc_kernel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/csrc)

if(MSVC)
    target_compile_options(oegproc_kernel PRIVATE /O2 /arch:AVX2 /fp:fast)
else()
    target_compile_options(oegproc_kernel PRIVATE -O3 -mavx2 -mfma -fPIC -Wall -Wextra -Wno-unused-parameter)
    if(WIN32)
        target_link_options(oegproc_kernel PRIVATE -static-libgcc)
    else()
        target_link_libraries(oegproc_kernel PRIVATE m)
    endif()
endif()
