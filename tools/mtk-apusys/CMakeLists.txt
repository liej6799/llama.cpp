cmake_minimum_required(VERSION 3.14)
project(mtk_apusys_tools LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

add_executable(apusys-matmul apusys-matmul.c)
add_executable(apusys_capture apusys_capture.c)
add_executable(apusys_probe apusys_probe.c)
add_executable(apusys_replay apusys_replay.c)

foreach(target apusys-matmul apusys_capture apusys_probe apusys_replay)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
endforeach()

if (ANDROID)
    add_executable(neuron_matmul neuron_matmul.c)
    add_executable(neuron_matmul16 neuron_matmul16.c)
    target_link_libraries(neuron_matmul PRIVATE neuralnetworks)
    target_link_libraries(neuron_matmul16 PRIVATE neuralnetworks m)
    target_compile_options(neuron_matmul PRIVATE -Wall -Wextra -Werror)
    target_compile_options(neuron_matmul16 PRIVATE -Wall -Wextra -Werror)
endif()
