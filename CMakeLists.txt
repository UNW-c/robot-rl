cmake_minimum_required(VERSION 3.16)

set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR arm)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

set(CMAKE_C_COMPILER_FORCED TRUE)
set(CMAKE_CXX_COMPILER_FORCED TRUE)
set(CMAKE_C_COMPILER arm-none-eabi-gcc)
set(CMAKE_ASM_COMPILER arm-none-eabi-gcc)
set(CMAKE_OBJCOPY arm-none-eabi-objcopy)
set(CMAKE_OBJDUMP arm-none-eabi-objdump)
set(SIZE arm-none-eabi-size)
set(CMAKE_AR arm-none-eabi-ar)
set(CMAKE_C_STANDARD 11)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(robot_mcu C ASM)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()

# STM32F103C8Tx (Cortex-M3, 无硬件FPU)
set(MCU_FLAGS -mcpu=cortex-m3 -mthumb)
set(LINKER_SCRIPT "${CMAKE_SOURCE_DIR}/STM32F103XX_FLASH.ld")

add_compile_options(
    ${MCU_FLAGS}
    -Wall
    -ffunction-sections
    -fdata-sections
    -fno-common
)

add_link_options(
    ${MCU_FLAGS}
    -T${LINKER_SCRIPT}
    -specs=nano.specs
    -Wl,-Map=${PROJECT_BINARY_DIR}/${PROJECT_NAME}.map,--cref
    -Wl,--gc-sections
    -Wl,--print-memory-usage
)

add_definitions(
    -DUSE_HAL_DRIVER
    -DSTM32F103xB
    -DARM_MATH_CM3
)

# 主/从板型编译开关: -DROBOT_BOARD=MASTER 或 -DROBOT_BOARD=SLAVE (当前默认: SLAVE)
set(ROBOT_BOARD "SLAVE" CACHE STRING "Board role: MASTER (4xBM50+IMU) or SLAVE (4xMG310)")
set_property(CACHE ROBOT_BOARD PROPERTY STRINGS "MASTER" "SLAVE")
option(ROBOT_SLAVE_DIAGNOSTIC "Unloaded MG310 bench: manually selected EN and PH outputs" OFF)
option(ROBOT_ENCODER_DIAGNOSTIC "Passive slave encoder sampling with motor commands locked out" OFF)
option(ROBOT_MG310_FIXED "Slave channel 2 fixed duty, enabled manually after boot" OFF)
if(ROBOT_MG310_FIXED)
    if(NOT ROBOT_BOARD STREQUAL "SLAVE" OR ROBOT_SLAVE_DIAGNOSTIC OR ROBOT_ENCODER_DIAGNOSTIC)
        message(FATAL_ERROR "MG310 fixed duty requires SLAVE with both other diagnostics OFF")
    endif()
    add_compile_definitions(ROBOT_MG310_FIXED=1)
endif()
option(ROBOT_MG310_TUNE "Slave channel 2 debug tuning: velocity/position PID and sine excitation" OFF)
if(ROBOT_MG310_TUNE)
    if(NOT ROBOT_BOARD STREQUAL "SLAVE" OR ROBOT_SLAVE_DIAGNOSTIC OR ROBOT_ENCODER_DIAGNOSTIC OR ROBOT_MG310_FIXED)
        message(FATAL_ERROR "MG310 tune requires SLAVE with all other diagnostics OFF")
    endif()
    add_compile_definitions(ROBOT_MG310_TUNE=1)
endif()
if(ROBOT_ENCODER_DIAGNOSTIC)
    if(NOT ROBOT_BOARD STREQUAL "SLAVE" OR ROBOT_SLAVE_DIAGNOSTIC)
        message(FATAL_ERROR "Encoder diagnostics require SLAVE with ROBOT_SLAVE_DIAGNOSTIC=OFF")
    endif()
    add_compile_definitions(ROBOT_ENCODER_DIAGNOSTIC=1)
endif()
if("${ROBOT_BOARD}" STREQUAL "SLAVE")
    add_definitions(-DROBOT_BOARD_SLAVE)
    if(ROBOT_SLAVE_DIAGNOSTIC)
        add_compile_definitions(ROBOT_SLAVE_DIAGNOSTIC=1)
        message(STATUS "MG310 bench enabled: disconnect motors and motor power")
    endif()
    message(STATUS "Building robot_mcu firmware for: SLAVE (4x MG310 + CAN feedback)")
else()
    add_definitions(-DROBOT_BOARD_MASTER)
    message(STATUS "Building robot_mcu firmware for: MASTER (4x BM50 + BMI088 + Host UART)")
endif()

include_directories(
    Core/Inc
    Drivers/STM32F1xx_HAL_Driver/Inc
    Drivers/STM32F1xx_HAL_Driver/Inc/Legacy
    Middlewares/Third_Party/FreeRTOS/Source/include
    Middlewares/Third_Party/FreeRTOS/Source/CMSIS_RTOS
    Middlewares/Third_Party/FreeRTOS/Source/portable/GCC/ARM_CM3
    Drivers/CMSIS/Device/ST/STM32F1xx/Include
    Drivers/CMSIS/Include
    Drivers/CMSIS/DSP/Include
    Middlewares/Third_Party/SEGGER/RTT
    Middlewares/Third_Party/SEGGER/Config
    bsp
    bsp/dwt
    bsp/log
    bsp/can
    bsp/usart
    bsp/spi
    bsp/iic
    bsp/gpio
    bsp/flash
    bsp/encoder
    modules
    modules/algorithm
    modules/encoder
    modules/BMI088
    modules/imu
    modules/daemon
    modules/message_center
    modules/motor
    modules/motor/pca9685
    modules/motor/bm50
    modules/motor/mg310
    modules/master_machine
    modules/can_comm
    app
    app/cmd
    app/chassis
)

set(CORE_HAL_RTOS_SOURCES
    Core/Src/main.c
    Core/Src/gpio.c
    Core/Src/freertos.c
    Core/Src/can.c
    Core/Src/dma.c
    Core/Src/i2c.c
    Core/Src/spi.c
    Core/Src/tim.c
    Core/Src/usart.c
    Core/Src/stm32f1xx_it.c
    Core/Src/stm32f1xx_hal_msp.c
    Core/Src/system_stm32f1xx.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_gpio_ex.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_can.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_rcc.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_rcc_ex.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_gpio.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_dma.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_cortex.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_pwr.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_flash.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_flash_ex.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_exti.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_i2c.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_spi.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_tim.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_tim_ex.c
    Drivers/STM32F1xx_HAL_Driver/Src/stm32f1xx_hal_uart.c
    Middlewares/Third_Party/FreeRTOS/Source/croutine.c
    Middlewares/Third_Party/FreeRTOS/Source/event_groups.c
    Middlewares/Third_Party/FreeRTOS/Source/list.c
    Middlewares/Third_Party/FreeRTOS/Source/queue.c
    Middlewares/Third_Party/FreeRTOS/Source/stream_buffer.c
    Middlewares/Third_Party/FreeRTOS/Source/tasks.c
    Middlewares/Third_Party/FreeRTOS/Source/timers.c
    Middlewares/Third_Party/FreeRTOS/Source/CMSIS_RTOS/cmsis_os.c
    Middlewares/Third_Party/FreeRTOS/Source/portable/MemMang/heap_4.c
    Middlewares/Third_Party/FreeRTOS/Source/portable/GCC/ARM_CM3/port.c
    Middlewares/Third_Party/SEGGER/RTT/SEGGER_RTT.c
    Middlewares/Third_Party/SEGGER/RTT/SEGGER_RTT_printf.c
)

set(BSP_SOURCES
    bsp/bsp_tools.c
    bsp/dwt/bsp_dwt.c
    bsp/log/bsp_log.c
    bsp/can/bsp_can.c
    bsp/usart/bsp_usart.c
    bsp/spi/bsp_spi.c
    bsp/iic/bsp_iic.c
    bsp/gpio/bsp_gpio.c
    bsp/flash/bsp_flash.c
    bsp/encoder/bsp_encoder.c
)

set(CMSIS_DSP_SOURCES
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_init_f32.c
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_add_f32.c
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_sub_f32.c
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_mult_f32.c
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_trans_f32.c
    Drivers/CMSIS/DSP/Source/MatrixFunctions/arm_mat_inverse_f32.c
    Drivers/CMSIS/DSP/Source/FastMathFunctions/arm_sin_f32.c
    Drivers/CMSIS/DSP/Source/FastMathFunctions/arm_cos_f32.c
    Drivers/CMSIS/DSP/Source/CommonTables/arm_common_tables.c
)

option(ROBOT_USE_VQF "Use six-axis VQF Lite instead of quaternion EKF" ON)
if(ROBOT_USE_VQF)
    add_compile_definitions(ROBOT_USE_VQF)
    set(FUSION_SOURCES modules/imu/vqf_lite.c)
else()
    set(FUSION_SOURCES modules/algorithm/kalman_filter.c modules/algorithm/QuaternionEKF.c)
endif()

set(MODULE_SOURCES
    modules/algorithm/controller.c
    modules/algorithm/user_lib.c
    ${FUSION_SOURCES}
    modules/algorithm/crc8.c
    modules/algorithm/crc16.c
    modules/encoder/encoder.c
    modules/BMI088/bmi088.c
    modules/imu/ins_task.c
    modules/daemon/daemon.c
    modules/message_center/message_center.c
    modules/motor/pca9685/pca9685.c
    modules/motor/bm50/bm50_motor.c
    modules/motor/mg310/mg310_motor.c
    modules/master_machine/master_process.c
    modules/can_comm/can_comm.c
)

set(APP_SOURCES
    app/robot.c
    app/cmd/robot_cmd.c
    app/chassis/chassis.c
)

set(ASM_SOURCES
    startup_stm32f103xb.s
    Middlewares/Third_Party/SEGGER/RTT/SEGGER_RTT_ASM_ARMv7M.s
)
set_source_files_properties(${ASM_SOURCES} PROPERTIES COMPILE_FLAGS "-x assembler-with-cpp")

if("${CMAKE_BUILD_TYPE}" STREQUAL "Release")
    add_compile_options(-Os)
elseif("${CMAKE_BUILD_TYPE}" STREQUAL "RelWithDebInfo")
    add_compile_options(-Os -g)
elseif("${CMAKE_BUILD_TYPE}" STREQUAL "MinSizeRel")
    add_compile_options(-Os)
else()
    # STM32F103C8Tx Flash 仅 64 KB, Debug 模式下采用 -Os 兼顾体积与完整 DWARF 调试符号
    add_compile_options(-Os -g -gdwarf-2)
endif()

add_executable(${PROJECT_NAME}.elf ${CORE_HAL_RTOS_SOURCES} ${BSP_SOURCES} ${CMSIS_DSP_SOURCES} ${MODULE_SOURCES} ${APP_SOURCES} ${ASM_SOURCES} ${LINKER_SCRIPT})
target_link_libraries(${PROJECT_NAME}.elf c m nosys)

add_custom_command(
    TARGET ${PROJECT_NAME}.elf POST_BUILD
    COMMAND ${CMAKE_OBJCOPY} -Oihex $<TARGET_FILE:${PROJECT_NAME}.elf> ${PROJECT_BINARY_DIR}/${PROJECT_NAME}.hex
    COMMAND ${CMAKE_OBJCOPY} -Obinary $<TARGET_FILE:${PROJECT_NAME}.elf> ${PROJECT_BINARY_DIR}/${PROJECT_NAME}.bin
    COMMAND ${SIZE} $<TARGET_FILE:${PROJECT_NAME}.elf>
    COMMENT "Building hex & bin and printing size"
)
