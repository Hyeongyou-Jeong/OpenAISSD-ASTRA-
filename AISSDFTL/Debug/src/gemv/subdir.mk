################################################################################
# Automatically-generated file. Do not edit!
################################################################################

# Add inputs and outputs from these tool invocations to the build variables 
C_SRCS += \
../src/gemv/gemv_dispatcher.c \
../src/gemv/gemv_scheduler.c \
../src/gemv/npu_driver.c 

OBJS += \
./src/gemv/gemv_dispatcher.o \
./src/gemv/gemv_scheduler.o \
./src/gemv/npu_driver.o 

C_DEPS += \
./src/gemv/gemv_dispatcher.d \
./src/gemv/gemv_scheduler.d \
./src/gemv/npu_driver.d 


# Each subdirectory must supply rules for building sources it contributes
src/gemv/%.o: ../src/gemv/%.c
	@echo 'Building file: $<'
	@echo 'Invoking: ARM v7 gcc compiler'
	arm-none-eabi-gcc -Wall -O0 -g3 -c -fmessage-length=0 -MT"$@" -mcpu=cortex-a9 -mfpu=vfpv3 -mfloat-abi=hard -I../../AISSDFTL_bsp/ps7_cortexa9_0/include -MMD -MP -MF"$(@:%.o=%.d)" -MT"$(@)" -o "$@" "$<"
	@echo 'Finished building: $<'
	@echo ' '


