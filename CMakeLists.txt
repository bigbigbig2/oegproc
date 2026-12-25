cmake_minimum_required(VERSION 3.20)
project(oegproc_kernel VERSION 4.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(oegproc_kernel SHARED csrc/oegproc_kernel.c)
target_include_directories(oegproc_kernel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/csrc)
if(WIN32)
    set_target_properties(oegproc_kernel PROPERTIES PREFIX "")
endif()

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

# Keep the offline tangent generator independent of the historical AVX2 kernel.
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/third_party/src/mikktspace/mikktspace.c" MIKK_C)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/third_party/src/mikktspace/mikktspace.h" MIKK_H)
if(NOT MIKK_C STREQUAL "de87e74107df766ce68108801262bd8d53899414236b59810509a8fc2a51e288"
   OR NOT MIKK_H STREQUAL "17fc433894f24c73753d548086cc4d8c5c0379f4a6edfb98b5da243e4f0bc3d0")
    message(FATAL_ERROR "MikkTSpace source hash mismatch, see third_party/algorithms.toml")
endif()
add_library(mikktspace STATIC third_party/src/mikktspace/mikktspace.c)
target_include_directories(mikktspace PUBLIC third_party/src/mikktspace)
set_target_properties(mikktspace PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(oegproc_asset SHARED
    csrc/asset.cpp
    csrc/material_operator.cpp
    csrc/material_band.cpp
    csrc/material_prior.cpp
    csrc/material_support_eval.cpp
    csrc/material_phasor.cpp
    csrc/material_halo_s3.cpp
    csrc/material_macroblock_b.cpp
)
target_link_libraries(oegproc_asset PRIVATE mikktspace)
target_include_directories(oegproc_asset SYSTEM PRIVATE
    third_party/src/fastnoiselite
    third_party/src/ryg_rans
)
target_compile_features(oegproc_asset PRIVATE cxx_std_20)
set_target_properties(oegproc_asset PROPERTIES CXX_EXTENSIONS OFF PREFIX "")
if(MSVC)
    target_compile_options(oegproc_asset PRIVATE /W4 /WX /fp:precise)
else()
    target_compile_options(oegproc_asset PRIVATE -Wall -Wextra -Werror)
    # Upstream FastNoiseLite intentionally wraps signed lattice hash products.
    set_source_files_properties(
        csrc/material_operator.cpp
        csrc/material_macroblock_b.cpp
        PROPERTIES COMPILE_OPTIONS -fwrapv
    )
    if(MINGW)
        target_link_options(oegproc_asset PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
endif()
install(TARGETS oegproc_asset oegproc_kernel RUNTIME DESTINATION . LIBRARY DESTINATION .)
install(FILES csrc/asset.h csrc/oegproc_kernel.h csrc/material_operator.h DESTINATION include/oegproc)
option(OEGPROC_BUILD_OFFLINE_MATERIAL "Build the offline OpenCV/msdfgen support initializer" OFF)
if(OEGPROC_BUILD_OFFLINE_MATERIAL)
    find_package(OpenCV 4.6.0 EXACT REQUIRED COMPONENTS core imgproc)
    add_library(oegproc_msdfgen_edges STATIC
        third_party/src/msdfgen/edge-segments.cpp
        third_party/src/msdfgen/equation-solver.cpp
    )
    target_compile_definitions(oegproc_msdfgen_edges PUBLIC MSDFGEN_PUBLIC= MSDFGEN_USE_CPP11)
    target_include_directories(oegproc_msdfgen_edges SYSTEM PUBLIC third_party/src/msdfgen)
    set_target_properties(oegproc_msdfgen_edges PROPERTIES POSITION_INDEPENDENT_CODE ON)
    add_library(oegproc_material_offline SHARED csrc/material_support.cpp)
    target_link_libraries(oegproc_material_offline PRIVATE oegproc_msdfgen_edges opencv_core opencv_imgproc)
    target_compile_features(oegproc_material_offline PRIVATE cxx_std_20)
    set_target_properties(oegproc_material_offline PROPERTIES CXX_EXTENSIONS OFF PREFIX "")
    if(MSVC)
        target_compile_options(oegproc_material_offline PRIVATE /W4 /WX /fp:precise)
    else()
        target_compile_options(oegproc_material_offline PRIVATE -Wall -Wextra -Werror)
        if(MINGW)
            target_link_options(oegproc_material_offline PRIVATE -static-libgcc -static-libstdc++)
        endif()
    endif()
    install(TARGETS oegproc_material_offline RUNTIME DESTINATION . LIBRARY DESTINATION .)
    install(FILES csrc/material_support.h DESTINATION include/oegproc)
endif()
include(CTest)
if(BUILD_TESTING)
    add_executable(mikk_parity tests/native/mikk_parity.cpp)
    target_include_directories(mikk_parity PRIVATE csrc)
    target_link_libraries(mikk_parity PRIVATE oegproc_asset mikktspace)
    target_compile_features(mikk_parity PRIVATE cxx_std_20)
    add_test(NAME mikk_parity COMMAND mikk_parity)

    add_executable(gate1_operator_parity
        tests/native/gate1_operator_parity.cpp
        tests/native/gate1_fastnoise_c.cpp
    )
    target_include_directories(gate1_operator_parity PRIVATE
        csrc
        third_party/src/fastnoiselite
    )
    target_compile_features(gate1_operator_parity PRIVATE cxx_std_20)
    target_link_libraries(gate1_operator_parity PRIVATE oegproc_asset)
    if(MSVC)
        target_compile_options(gate1_operator_parity PRIVATE /W4 /WX /fp:precise)
    else()
        target_compile_options(gate1_operator_parity PRIVATE -Wall -Wextra -Werror)
        set_source_files_properties(tests/native/gate1_fastnoise_c.cpp PROPERTIES COMPILE_OPTIONS -fwrapv)
    endif()
    add_test(NAME gate1_operator_parity COMMAND gate1_operator_parity)

    add_executable(gate2_physical_units tests/native/gate2_physical_units.cpp)
    target_include_directories(gate2_physical_units PRIVATE csrc)
    target_link_libraries(gate2_physical_units PRIVATE oegproc_asset)
    target_compile_features(gate2_physical_units PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(gate2_physical_units PRIVATE /W4 /WX /fp:precise)
    else()
        target_compile_options(gate2_physical_units PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME gate2_physical_units COMMAND gate2_physical_units)
    if(OEGPROC_BUILD_OFFLINE_MATERIAL)
        add_executable(gate1_support_parity tests/native/gate1_support_parity.cpp)
        target_include_directories(gate1_support_parity PRIVATE csrc)
        target_compile_features(gate1_support_parity PRIVATE cxx_std_20)
        target_link_libraries(gate1_support_parity PRIVATE oegproc_material_offline oegproc_asset)
        add_test(NAME gate1_support_parity COMMAND gate1_support_parity)
    endif()
endif()
