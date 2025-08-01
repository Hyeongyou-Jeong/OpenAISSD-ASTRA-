//////////////////////////////////////////////////////////////////////////////////
// nvme_io_cmd.c for Cosmos+ OpenSSD
// Copyright (c) 2016 Hanyang University ENC Lab.
// Contributed by Yong Ho Song <yhsong@enc.hanyang.ac.kr>
//				  Youngjin Jo <yjjo@enc.hanyang.ac.kr>
//				  Sangjin Lee <sjlee@enc.hanyang.ac.kr>
//				  Jaewook Kwak <jwkwak@enc.hanyang.ac.kr>
//
// This file is part of Cosmos+ OpenSSD.
//
// Cosmos+ OpenSSD is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 3, or (at your option)
// any later version.
//
// Cosmos+ OpenSSD is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
// See the GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Cosmos+ OpenSSD; see the file COPYING.
// If not, see <http://www.gnu.org/licenses/>.
//////////////////////////////////////////////////////////////////////////////////

//////////////////////////////////////////////////////////////////////////////////
// Company: ENC Lab. <http://enc.hanyang.ac.kr>
// Engineer: Sangjin Lee <sjlee@enc.hanyang.ac.kr>
//			 Jaewook Kwak <jwkwak@enc.hanyang.ac.kr>
//
// Project Name: Cosmos+ OpenSSD
// Design Name: Cosmos+ Firmware
// Module Name: NVMe IO Command Handler
// File Name: nvme_io_cmd.c
//
// Version: v1.0.1
//
// Description:
//   - handles NVMe IO command
//////////////////////////////////////////////////////////////////////////////////

//////////////////////////////////////////////////////////////////////////////////
// Revision History:
//
// * v1.0.1
//   - header file for buffer is changed from "ia_lru_buffer.h" to "lru_buffer.h"
//
// * v1.0.0
//   - First draft
//////////////////////////////////////////////////////////////////////////////////

#include "xil_types.h"
#include "xil_printf.h"
#include "xtime_l.h"
#include "xparameters.h"

#include "stdio.h"
#include "debug.h"
#include "io_access.h"

#include "nvme.h"
#include "host_lld.h"
#include "nvme_io_cmd.h"
#include "../gemv/gemv_dispatcher.h"


#include "../ftl_config.h"
#include "../request_transform.h"
#include "../gemv/npu_driver.h"

void handle_nvme_io_read(unsigned int cmdSlotTag, NVME_IO_COMMAND *nvmeIOCmd)
{
	IO_READ_COMMAND_DW12 readInfo12;
	//IO_READ_COMMAND_DW13 readInfo13;
	//IO_READ_COMMAND_DW15 readInfo15;
	unsigned int startLba[2];
	unsigned int nlb;

	readInfo12.dword = nvmeIOCmd->dword[12];
	//readInfo13.dword = nvmeIOCmd->dword[13];
	//readInfo15.dword = nvmeIOCmd->dword[15];

	startLba[0] = nvmeIOCmd->dword[10];
	startLba[1] = nvmeIOCmd->dword[11];
	nlb = readInfo12.NLB;

	ASSERT(startLba[0] < storageCapacity_L && (startLba[1] < STORAGE_CAPACITY_H || startLba[1] == 0));
	//ASSERT(nlb < MAX_NUM_OF_NLB);
	ASSERT((nvmeIOCmd->PRP1[0] & 0x3) == 0 && (nvmeIOCmd->PRP2[0] & 0x3) == 0); //error
	ASSERT(nvmeIOCmd->PRP1[1] < 0x10000 && nvmeIOCmd->PRP2[1] < 0x10000);

	ReqTransNvmeToSlice(cmdSlotTag, startLba[0], nlb, IO_NVM_READ);
}


void handle_nvme_io_write(unsigned int cmdSlotTag, NVME_IO_COMMAND *nvmeIOCmd)
{
	IO_WRITE_COMMAND_DW12 writeInfo12;
	//IO_READ_COMMAND_DW13 writeInfo13;
	//IO_READ_COMMAND_DW15 writeInfo15;
	unsigned int startLba[2];
	unsigned int nlb;

	writeInfo12.dword = nvmeIOCmd->dword[12];
	//writeInfo13.dword = nvmeIOCmd->dword[13];
	//writeInfo15.dword = nvmeIOCmd->dword[15];

	//if(writeInfo12.FUA == 1)
	//	xil_printf("write FUA\r\n");

	startLba[0] = nvmeIOCmd->dword[10];
	startLba[1] = nvmeIOCmd->dword[11];
	nlb = writeInfo12.NLB;

	ASSERT(startLba[0] < storageCapacity_L && (startLba[1] < STORAGE_CAPACITY_H || startLba[1] == 0));
	//ASSERT(nlb < MAX_NUM_OF_NLB);
	ASSERT((nvmeIOCmd->PRP1[0] & 0xF) == 0 && (nvmeIOCmd->PRP2[0] & 0xF) == 0);
	ASSERT(nvmeIOCmd->PRP1[1] < 0x10000 && nvmeIOCmd->PRP2[1] < 0x10000);

	ReqTransNvmeToSlice(cmdSlotTag, startLba[0], nlb, IO_NVM_WRITE);
}

//hgjeong: NVME GEMV Request
void handle_nvme_io_act_write(unsigned int cmdSlotTag, NVME_IO_COMMAND *nvmeIOCmd)
{
	IO_WRITE_COMMAND_DW12 writeInfo12;
	//IO_READ_COMMAND_DW13 writeInfo13;
	//IO_READ_COMMAND_DW15 writeInfo15;
	unsigned int startLba[2];
	unsigned int nlb;

	writeInfo12.dword = nvmeIOCmd->dword[12];
	//writeInfo13.dword = nvmeIOCmd->dword[13];
	//writeInfo15.dword = nvmeIOCmd->dword[15];

	//if(writeInfo12.FUA == 1)
	//	xil_printf("write FUA\r\n");

	startLba[0] = nvmeIOCmd->dword[10];
	startLba[1] = nvmeIOCmd->dword[11];
	nlb = writeInfo12.NLB;

	ASSERT(startLba[0] < storageCapacity_L && (startLba[1] < STORAGE_CAPACITY_H || startLba[1] == 0));
	//ASSERT(nlb < MAX_NUM_OF_NLB);
	ASSERT((nvmeIOCmd->PRP1[0] & 0xF) == 0 && (nvmeIOCmd->PRP2[0] & 0xF) == 0);
	ASSERT(nvmeIOCmd->PRP1[1] < 0x10000 && nvmeIOCmd->PRP2[1] < 0x10000);

	ReqTransNvmeToSlice(cmdSlotTag, startLba[0], nlb, IO_NVM_WRITE);
}

void handle_nvme_io_act_read(unsigned int cmdSlotTag, NVME_IO_COMMAND *nvmeIOCmd)
{
	IO_READ_COMMAND_DW12 readInfo12;
	//IO_READ_COMMAND_DW13 readInfo13;
	//IO_READ_COMMAND_DW15 readInfo15;
	unsigned int startLba[2];
	unsigned int nlb;

	readInfo12.dword = nvmeIOCmd->dword[12];
	//readInfo13.dword = nvmeIOCmd->dword[13];
	//readInfo15.dword = nvmeIOCmd->dword[15];

	startLba[0] = nvmeIOCmd->dword[10];
	startLba[1] = nvmeIOCmd->dword[11];
	nlb = readInfo12.NLB;

	ASSERT(startLba[0] < storageCapacity_L && (startLba[1] < STORAGE_CAPACITY_H || startLba[1] == 0));
	//ASSERT(nlb < MAX_NUM_OF_NLB);
	ASSERT((nvmeIOCmd->PRP1[0] & 0x3) == 0 && (nvmeIOCmd->PRP2[0] & 0x3) == 0); //error
	ASSERT(nvmeIOCmd->PRP1[1] < 0x10000 && nvmeIOCmd->PRP2[1] < 0x10000);

	ReqTransNvmeToSlice(cmdSlotTag, startLba[0], nlb, IO_NVM_READ);
}

void handle_nvme_io_gemv(unsigned int cmdSlotTag, NVME_IO_COMMAND *nvmeIOCmd)
{
	IO_GEMV_COMMAND_DW2 gemvInfo2;
	IO_GEMV_COMMAND_DW3 gemvInfo3;
	IO_GEMV_COMMAND_DW4 gemvInfo4;
	//IO_GEMV_COMMAND_DW10 gemvInfo10; //Weight Logical Address
	IO_GEMV_COMMAND_DW12 gemvInfo12; //Ifmap DRAM Buffer Address
	IO_GEMV_COMMAND_DW13 gemvInfo13; //Ofmap DRAM Buffer Address

	unsigned int startLba[2];
	unsigned int ifmapBufferAddr, ofmapBufferAddr;
	unsigned int weightLogicalAddr;
	unsigned int nlb;

	gemvInfo2.dword = nvmeIOCmd->dword[2];
	gemvInfo3.dword = nvmeIOCmd->dword[3];
	gemvInfo4.dword = nvmeIOCmd->dword[4];
	gemvInfo12.dword = nvmeIOCmd->dword[12];
	gemvInfo13.dword = nvmeIOCmd->dword[13];
	//gemvInfo15.dword = nvmeIOCmd->dword[15];
	//xil_printf("\r\ngemvInfo2,3,4: %d,%d,%d\r\n",gemvInfo2.dword,gemvInfo3.dword,gemvInfo4.dword);
	startLba[0] = nvmeIOCmd->dword[10];
	startLba[1] = nvmeIOCmd->dword[11];

	ASSERT(startLba[0] < storageCapacity_L && (startLba[1] < STORAGE_CAPACITY_H || startLba[1] == 0));

	weightLogicalAddr = startLba[0];
	ifmapBufferAddr = IFMAP_BUFFER_BASE_ADDR + gemvInfo12.IfmapAddr;
	ofmapBufferAddr = OFMAP_BUFFER_BASE_ADDR + gemvInfo13.OfmapAddr;
	ASSERT(ifmapBufferAddr >= IFMAP_BUFFER_BASE_ADDR && ifmapBufferAddr < OFMAP_BUFFER_BASE_ADDR);
	ASSERT(ofmapBufferAddr >= OFMAP_BUFFER_BASE_ADDR && ofmapBufferAddr < WEIGHT_BUFFER_BASE_ADDR);

	//xil_printf("\r\nIfmap Address: %08x\r\nOfmap Address: %08x\r\nWeight Address: %08x\r\n",ifmapBufferAddr,ofmapBufferAddr,weightLogicalAddr);

	//ASSERT(nlb < MAX_NUM_OF_NLB);
	ASSERT((nvmeIOCmd->PRP1[0] & 0xF) == 0 && (nvmeIOCmd->PRP2[0] & 0xF) == 0);
	ASSERT(nvmeIOCmd->PRP1[1] < 0x10000 && nvmeIOCmd->PRP2[1] < 0x10000);

	gemv_dispatcher(cmdSlotTag, ifmapBufferAddr, ofmapBufferAddr, weightLogicalAddr);

}

void handle_nvme_io_cmd(NVME_COMMAND *nvmeCmd)
{
	XTime tStart, tEnd;
	double elapsedTime;
	NVME_IO_COMMAND *nvmeIOCmd;
	NVME_COMPLETION nvmeCPL;
	unsigned int opc;
	nvmeIOCmd = (NVME_IO_COMMAND*)nvmeCmd->cmdDword;
	/*xil_printf("\r\n\r\nOPCode = 0x%X\r\n", nvmeIOCmd->OPC); //hgjeong
	xil_printf("CMD ID = 0x%X\r\n", nvmeIOCmd->CID);
	xil_printf("PRP1[63:32] = 0x%X, PRP1[31:0] = 0x%X\r\n", nvmeIOCmd->PRP1[1], nvmeIOCmd->PRP1[0]);
	xil_printf("PRP2[63:32] = 0x%X, PRP2[31:0] = 0x%X\r\n", nvmeIOCmd->PRP2[1], nvmeIOCmd->PRP2[0]);
	xil_printf("dword0 = 0x%X\r\n", nvmeCmd->cmdDword[0]);
	xil_printf("dword1 = 0x%X\r\n", nvmeCmd->cmdDword[1]);
	xil_printf("dword2 = 0x%X\r\n", nvmeCmd->cmdDword[2]);
	xil_printf("dword3 = 0x%X\r\n", nvmeCmd->cmdDword[3]);
	xil_printf("dword4 = 0x%X\r\n", nvmeCmd->cmdDword[4]);
	xil_printf("dword5 = 0x%X\r\n", nvmeCmd->cmdDword[5]);
	xil_printf("dword6 = 0x%X\r\n", nvmeCmd->cmdDword[6]);
	xil_printf("dword7 = 0x%X\r\n", nvmeCmd->cmdDword[7]);
	xil_printf("dword8 = 0x%X\r\n", nvmeCmd->cmdDword[8]);
	xil_printf("dword9 = 0x%X\r\n", nvmeCmd->cmdDword[9]);
	xil_printf("dword10 = 0x%X\r\n", nvmeCmd->cmdDword[10]);
	xil_printf("dword11 = 0x%X\r\n", nvmeCmd->cmdDword[11]);
	xil_printf("dword12 = 0x%X\r\n", nvmeCmd->cmdDword[12]);
	xil_printf("dword13 = 0x%X\r\n", nvmeCmd->cmdDword[13]);
	xil_printf("dword14 = 0x%X\r\n", nvmeCmd->cmdDword[14]);
	xil_printf("dword15 = 0x%X\r\n", nvmeCmd->cmdDword[15]);
	 */

	opc = (unsigned int)nvmeIOCmd->OPC;

	switch(opc)
	{
		case IO_NVM_FLUSH: //0x00
		{
			xil_printf("IO Flush Command\r\n");
			nvmeCPL.dword[0] = 0;
			nvmeCPL.specific = 0x0;
			set_auto_nvme_cpl(nvmeCmd->cmdSlotTag, nvmeCPL.specific, nvmeCPL.statusFieldWord);
			break;
		}
		case IO_NVM_WRITE: //0x01
		{
			//xil_printf("IO Write Command\r\n\r\n");
			handle_nvme_io_write(nvmeCmd->cmdSlotTag, nvmeIOCmd);
			break;
		}
		case IO_NVM_READ: //0x02
		{
			//xil_printf("IO Read Command\r\n\r\n");
			handle_nvme_io_read(nvmeCmd->cmdSlotTag, nvmeIOCmd);
			break;
		}
		case IO_NVM_ACT_WRITE: //0x80
		{
			//xil_printf("IO Activation Write Command\r\n\r\n");
			//XTime_GetTime(&tStart);
			handle_nvme_io_act_write(nvmeCmd->cmdSlotTag, nvmeIOCmd);
			//XTime_GetTime(&tEnd);
			//elapsedTime = (2 * (double)(tEnd - tStart) / (double)XPAR_CPU_CORTEXA9_CORE_CLOCK_FREQ_HZ) * 1000;
			//printf("Activation Write Total execution time: %f ms\r\n", elapsedTime);
			break;
		}
		case IO_NVM_ACT_READ: //0x80
		{
			//xil_printf("IO Activation Read Command\r\n\r\n");
			//XTime_GetTime(&tStart);
			handle_nvme_io_act_read(nvmeCmd->cmdSlotTag, nvmeIOCmd);
			//nvmeIOCmd->OPC = IO_NVM_READ;
			//XTime_GetTime(&tEnd);
			//elapsedTime = (2 * (double)(tEnd - tStart) / (double)XPAR_CPU_CORTEXA9_CORE_CLOCK_FREQ_HZ) * 1000;
			//printf("Activation Read Total execution time: %f ms\r\n", elapsedTime);
			break;
		}
		case IO_NVM_GEMV: //0x80
		{
			//xil_printf("IO GEMV Command\r\n\r\n");
		    //XTime_GetTime(&tStart);
			handle_nvme_io_gemv(nvmeCmd->cmdSlotTag, nvmeIOCmd);
		    //XTime_GetTime(&tEnd);
		    //elapsedTime = (2 * (double)(tEnd - tStart) / (double)XPAR_CPU_CORTEXA9_CORE_CLOCK_FREQ_HZ) * 1000;
		    //printf("GEMV Total execution time: %f ms\r\n", elapsedTime);
			break;
		}
		default:
		{
			xil_printf("Not Support IO Command OPC: %X\r\n\r\n", opc);
			ASSERT(0);
			break;
		}
	}
}

