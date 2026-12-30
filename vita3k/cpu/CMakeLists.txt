set(SOURCE_LIST
include/cpu/arm.h
include/cpu/state.h
include/cpu/common.h
include/cpu/disasm/functions.h
include/cpu/disasm/state.h

src/arm.cpp
src/disasm.cpp
src/cpu.cpp
)

set(VITA3K_HAS_DYNARMIC OFF)
if(ARCHITECTURE STREQUAL "x86_64" OR ARCHITECTURE STREQUAL "arm64" OR ARCHITECTURE STREQUAL "riscv")
	set(VITA3K_HAS_DYNARMIC ON)
	list(APPEND SOURCE_LIST
		include/cpu/impl/dynarmic_cpu.h
		src/dynarmic_cpu.cpp
	)
else()
	list(APPEND SOURCE_LIST
		include/cpu/impl/interpreter_cpu.h
		src/interpreter_cpu.cpp
	)
endif()

add_library(
cpu
STATIC
${SOURCE_LIST}
)

source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} FILES ${SOURCE_LIST})

target_include_directories(cpu PUBLIC include)
target_link_libraries(cpu PUBLIC mem util)
if(VITA3K_HAS_DYNARMIC)
	target_compile_definitions(cpu PRIVATE VITA3K_USE_DYNARMIC)
	target_link_libraries(cpu PRIVATE dynarmic capstone merry::mcl)
else()
	target_link_libraries(cpu PRIVATE capstone)
endif()
