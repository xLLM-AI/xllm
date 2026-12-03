# Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0.

add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../third_party/cpprestsdk" cpprestsdk)
set(CPPREST_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/../third_party/cpprestsdk/Release/include")

# GCC 12+ reports warnings in cpprestsdk's optimized code with -Werror.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12)
  target_compile_options(cpprest PRIVATE -Wno-restrict -Wno-attributes)
endif()
