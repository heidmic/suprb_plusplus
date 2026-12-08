cmake_minimum_required(VERSION 3.14)
project(suprb_cpp VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(SUPRB_BUILD_TESTS "Build the test suite" ON)
option(SUPRB_BUILD_EXAMPLES "Build the example programs" ON)
option(SUPRB_BUILD_PYTHON "Build the Python extension suprb_cpp._core (needs pybind11)" OFF)

find_package(Threads REQUIRED)

file(GLOB SUPRB_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
add_library(suprb ${SUPRB_SOURCES})
add_library(suprb::suprb ALIAS suprb)
target_include_directories(suprb PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(suprb PUBLIC Threads::Threads)
if(MSVC)
  target_compile_options(suprb PRIVATE /W4 /permissive-)
else()
  target_compile_options(suprb PRIVATE -Wall -Wextra -Wpedantic)
endif()
# Bit-identical results across platforms: no a*b+c -> FMA contraction.
# PUBLIC, because the inline RNG/math headers are compiled into dependents too.
if(MSVC)
  target_compile_options(suprb PUBLIC /fp:precise)
else()
  target_compile_options(suprb PUBLIC -ffp-contract=off)
endif()

if(SUPRB_BUILD_EXAMPLES)
  add_executable(suprb_example examples/suprb_example.cpp)
  target_link_libraries(suprb_example PRIVATE suprb)
  add_executable(suprb_predict examples/suprb_predict.cpp)
  target_link_libraries(suprb_predict PRIVATE suprb)
endif()

if(SUPRB_BUILD_TESTS)
  enable_testing()
  add_executable(test_suprb tests/test_suprb.cpp)
  target_link_libraries(test_suprb PRIVATE suprb)
  target_compile_definitions(test_suprb PRIVATE
    SUPRB_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  add_test(NAME test_suprb COMMAND test_suprb)
  add_executable(test_components tests/test_components.cpp)
  target_link_libraries(test_components PRIVATE suprb)
  add_test(NAME test_components COMMAND test_components)
  add_executable(test_categorical tests/test_categorical.cpp)
  target_link_libraries(test_categorical PRIVATE suprb)
  add_test(NAME test_categorical COMMAND test_categorical)
  add_executable(test_rs tests/test_rs.cpp)
  target_link_libraries(test_rs PRIVATE suprb)
  add_test(NAME test_rs COMMAND test_rs)
  add_executable(test_budget tests/test_budget.cpp)
  target_link_libraries(test_budget PRIVATE suprb)
  add_test(NAME test_budget COMMAND test_budget)
endif()

if(SUPRB_BUILD_PYTHON)
  set_target_properties(suprb PROPERTIES POSITION_INDEPENDENT_CODE ON)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core python/src/bindings.cpp)
  target_link_libraries(_core PRIVATE suprb)
  # In-place build: the module lands next to the pure-Python package, so
  # PYTHONPATH=<repo>/python works without pip. (pip install . uses setup.py.)
  set_target_properties(_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/suprb_cpp
    LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/python/suprb_cpp
    LIBRARY_OUTPUT_DIRECTORY_DEBUG ${CMAKE_CURRENT_SOURCE_DIR}/python/suprb_cpp)
endif()

install(TARGETS suprb EXPORT suprbTargets ARCHIVE DESTINATION lib LIBRARY DESTINATION lib)
install(DIRECTORY include/suprb DESTINATION include)
install(EXPORT suprbTargets NAMESPACE suprb:: DESTINATION lib/cmake/suprb)
