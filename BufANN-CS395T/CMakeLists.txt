# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT license.

if(MSVC)
	cmake_minimum_required(VERSION 3.15)
else()
	cmake_minimum_required(VERSION 3.10)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

#set(CMAKE_USER_MAKE_RULES_OVERRIDE "${CMAKE_CURRENT_LIST_DIR}/CompilerOptions.cmake")
if(MSVC)
	set(CMAKE_CXX_COMPILER $ENV{VCToolsInstallDir}/bin/Hostx64/x64/cl.exe)
	set(CMAKE_CXX_LINK_EXECUTABLE $ENV{VCToolsInstallDir}/bin/Hostx64/x64/link.exe)
else()
	if(NOT DEFINED CMAKE_CXX_COMPILER)
		if(EXISTS "/lusr/bin/g++-15")
			set(CMAKE_CXX_COMPILER /lusr/bin/g++-15)
		elseif(EXISTS "/lusr/bin/g++-14")
			set(CMAKE_CXX_COMPILER /lusr/bin/g++-14)
		elseif(EXISTS "/lusr/bin/g++-11")
			set(CMAKE_CXX_COMPILER /lusr/bin/g++-11)
		else()
			set(CMAKE_CXX_COMPILER g++)
		endif()
	endif()
	if(NOT DEFINED CMAKE_C_COMPILER)
		if(EXISTS "/lusr/bin/gcc-15")
			set(CMAKE_C_COMPILER /lusr/bin/gcc-15)
		elseif(EXISTS "/lusr/bin/gcc-14")
			set(CMAKE_C_COMPILER /lusr/bin/gcc-14)
		elseif(EXISTS "/lusr/bin/gcc-11")
			set(CMAKE_C_COMPILER /lusr/bin/gcc-11)
		else()
			set(CMAKE_C_COMPILER gcc)
		endif()
	endif()
endif()

project(BufANN)
add_definitions(-DBUFANN_NODEMAP_BACKEND_FOLLY=1)
include_directories(${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/include/tsl/include ${PROJECT_SOURCE_DIR}/include/dll ${PROJECT_SOURCE_DIR}/include/ols)

add_definitions(-DFMT_LOCALE -DFMT_SHARED -DGFLAGS_IS_A_DLL=0 -DGLOG_USE_GLOG_EXPORT)

#OpenMP
find_package(OpenMP)
if (OPENMP_FOUND)
    set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
else()
    message(FATAL_ERROR "No OpenMP support")
endif()


function(checkEnvAndSetLocalVar env_var msg local_var)
	if (NOT EXISTS "$ENV{${env_var}}" )
		message (FATAL_ERROR ${msg})
	else()
		if ($ENV{${env_var}} MATCHES "\\$"  OR $ENV{${env_var}} MATCHES "/$" )
			set(${local_var} $ENV{${env_var}} PARENT_SCOPE)
		else()
			message(STATUS "Appending trailing backslash to ${env_var}")
			set(${local_var} "$ENV{${env_var}}\\" PARENT_SCOPE)
		endif()
	endif()
endfunction()

	

#MKL Config
if (MSVC)
	checkEnvAndSetLocalVar("INTEL_ROOT" "Please install Intel MKL libraries and set the env variable INTEL_ROOT to the intel software directory. Should be similar to: C:\\Program Files (x86)\\IntelSWTools\\compilers_and_libraries\\windows\\. " "INTEL_ROOT")
	set(MKL_ROOT ${INTEL_ROOT}/mkl)
	add_compile_options(/arch:AVX2 /Qpar)
	link_libraries("${INTEL_ROOT}/mkl/lib/intel64/mkl_core_dll.lib" "${INTEL_ROOT}/mkl/lib/intel64/mkl_rt.lib"  "${INTEL_ROOT}/mkl/lib/intel64/mkl_intel_thread_dll.lib" "${INTEL_ROOT}/compiler/lib/intel64/libiomp5md.lib"  "${INTEL_ROOT}/mkl/lib/intel64/mkl_intel_ilp64_dll.lib" "${INTEL_ROOT}/mkl/lib/intel64/mkl_sequential_dll.lib")
	checkEnvAndSetLocalVar("BOOST_ROOT" "Please install Boost (1.71 or greater) from www.boost.org and set the env var BOOST_ROOT to the boost directory." "BOOST_ROOT")

else()
	if(DEFINED ENV{MKLROOT} AND EXISTS "$ENV{MKLROOT}/include/mkl.h")
		set(MKL_ROOT "$ENV{MKLROOT}")
	elseif(EXISTS "/opt/intel/oneapi/mkl/latest/include/mkl.h")
		set(MKL_ROOT "/opt/intel/oneapi/mkl/latest")
	else()
		set(MKL_ROOT "/opt/intel/compilers_and_libraries/linux/mkl")
	endif()
	if(NOT EXISTS "${MKL_ROOT}/include/mkl.h")
		message(FATAL_ERROR "MKL headers not found under ${MKL_ROOT}; install oneMKL or set MKLROOT")
	endif()

	if(EXISTS "${MKL_ROOT}/lib/libmkl_core.so")
		set(MKL_LIB_DIR "${MKL_ROOT}/lib")
		get_filename_component(ONEAPI_MKL_PARENT "${MKL_ROOT}" DIRECTORY)
		get_filename_component(INTEL_ROOT "${ONEAPI_MKL_PARENT}" DIRECTORY)
		set(MKL_IOMP_DIRS
			"${INTEL_ROOT}/compiler/latest/lib"
			"${INTEL_ROOT}/redist/lib")
	else()
		set(INTEL_ROOT "/opt/intel/compilers_and_libraries/linux")
		set(MKL_LIB_DIR "${MKL_ROOT}/lib/intel64")
		set(MKL_IOMP_DIRS "${INTEL_ROOT}/lib/intel64")
	endif()

	find_library(MKL_ILP64_LIB NAMES mkl_intel_ilp64 PATHS "${MKL_LIB_DIR}" NO_DEFAULT_PATH)
	find_library(MKL_THREAD_LIB NAMES mkl_intel_thread PATHS "${MKL_LIB_DIR}" NO_DEFAULT_PATH)
	find_library(MKL_CORE_LIB NAMES mkl_core PATHS "${MKL_LIB_DIR}" NO_DEFAULT_PATH)
	find_library(MKL_IOMP_LIB NAMES iomp5 PATHS ${MKL_IOMP_DIRS} NO_DEFAULT_PATH)
	if(NOT MKL_ILP64_LIB OR NOT MKL_THREAD_LIB OR NOT MKL_CORE_LIB OR NOT MKL_IOMP_LIB)
		message(FATAL_ERROR "Could not find the required MKL ILP64/threading libraries under ${MKL_ROOT}")
	endif()

	add_compile_options(-m64 -Wl,--no-as-needed)
	link_libraries(${MKL_ILP64_LIB} ${MKL_THREAD_LIB} ${MKL_CORE_LIB} ${MKL_IOMP_LIB} pthread m dl)
	set(CMAKE_BUILD_RPATH "${MKL_LIB_DIR};${MKL_IOMP_DIRS}")
endif()

add_definitions(-DMKL_ILP64)
include_directories(include ${INTEL_ROOT}/include ${MKL_ROOT}/include /usr/include/mkl ${BOOST_ROOT})


#Main compiler/linker settings 
if(MSVC)
	#language options
	add_compile_options(/permissive- /openmp:experimental /Zc:wchar_t /Zc:twoPhase- /Zc:forScope /Zc:inline /WX- /std:c++14 /Gd /W3 /MP /Zi /FC /nologo /diagnostics:classic) 
	#code generation options
	add_compile_options(/Qpar /fp:fast /Zp8 /fp:except- /EHsc /GS- /Gm- /Gy )
	#optimization options
	add_compile_options(/Ot /Oy /Oi)
	#path options
	#add_compile_options(/Fdx64/Release/vc141.pdb /Fox64/Release/)
	add_definitions(-DUSE_AVX2 -DUSE_ACCELERATED_PQ -D_WINDOWS -DNOMINMAX -DUNICODE)
	
	set(CMAKE_SHARED_LIBRARY_CXX_LINK_FLAGS "/MANIFEST /MACHINE:X64 /DEBUG:FULL /LTCG:incremental /NXCOMPAT /DYNAMICBASE /OPT:REF /SUBSYSTEM:CONSOLE /MANIFESTUAC:\"level='asInvoker' uiAccess='false'\"")
	set(CMAKE_EXECUTABLE_CXX_LINK_FLAGS "/MANIFEST /MACHINE:X64 /DEBUG:FULL /LTCG:incremental /NXCOMPAT /DYNAMICBASE /OPT:REF /SUBSYSTEM:CONSOLE /MANIFESTUAC:\"level='asInvoker' uiAccess='false'\"")

	set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} /D_DEBUG")
	set(CMAKE_SHARED_LIBRARY_CXX_LINK_FLAGS_DEBUG "${CMAKE_SHARED_LIBRARY_CXX_LINK_FLAGS_DEBUG} /DEBUG")

	set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_DEBUG ${PROJECT_SOURCE_DIR}/x64/Debug)
	set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_DEBUG ${PROJECT_SOURCE_DIR}/x64/Debug)
	set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_DEBUG ${PROJECT_SOURCE_DIR}/x64/Debug)

	set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE ${PROJECT_SOURCE_DIR}/x64/Release)
	set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE ${PROJECT_SOURCE_DIR}/x64/Release)
	set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE ${PROJECT_SOURCE_DIR}/x64/Release)
else()
	set(ENV{TCMALLOC_LARGE_ALLOC_REPORT_THRESHOLD} 500000000000)
    #set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -DDEBUG -O0 -fsanitize=address -fsanitize=leak -fsanitize=undefined")
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -DDEBUG -Wall -Wextra")
	set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -Ofast -DNDEBUG -march=native -mtune=native -ftree-vectorize")
	add_compile_options(-march=native -Wall -fno-builtin-malloc -fno-builtin-calloc -fno-builtin-realloc -fno-builtin-free -fopenmp -fopenmp-simd -funroll-loops -Wfatal-errors -DUSE_ACCELERATED_PQ -DUSE_AVX2)
endif()

add_subdirectory(src)
add_subdirectory(tests)
