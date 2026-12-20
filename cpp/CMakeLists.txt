cmake_minimum_required(VERSION 3.16)
project(radar_hsi_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ORT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include" CACHE PATH "ONNX Runtime include dir")

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND AND NOT ORT_LIB_PATH)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import onnxruntime, pathlib; p = pathlib.Path(onnxruntime.__file__).parent / 'capi'; libs = sorted(p.glob('libonnxruntime.so*')); print(libs[0] if libs else '')"
        OUTPUT_VARIABLE _PY_ORT_LIB
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_PY_ORT_LIB)
        set(ORT_LIB_PATH "${_PY_ORT_LIB}" CACHE FILEPATH "Path to libonnxruntime.so")
    endif()
endif()

add_executable(radar_hsi_engine src/radar_hsi_engine.cpp)
target_compile_options(radar_hsi_engine PRIVATE -O3 -Wall -Wextra)

if(EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h" AND EXISTS "${ORT_LIB_PATH}")
    message(STATUS "Building radar_hsi_engine WITH ONNX Runtime: ${ORT_LIB_PATH}")
    target_compile_definitions(radar_hsi_engine PRIVATE RADAR_HSI_USE_ORT=1)
    target_include_directories(radar_hsi_engine PRIVATE "${ORT_INCLUDE_DIR}")
    get_filename_component(_ORT_LIB_DIR "${ORT_LIB_PATH}" DIRECTORY)
    target_link_libraries(radar_hsi_engine PRIVATE "${ORT_LIB_PATH}")
    set_target_properties(radar_hsi_engine PROPERTIES
        BUILD_RPATH "${_ORT_LIB_DIR}"
        INSTALL_RPATH "${_ORT_LIB_DIR}"
    )
else()
    message(WARNING "ONNX Runtime headers/lib not found; building radar_hsi_engine without ORT inference")
endif()

enable_testing()
add_test(NAME radar_hsi_cpp_self_test COMMAND radar_hsi_engine --self-test)
