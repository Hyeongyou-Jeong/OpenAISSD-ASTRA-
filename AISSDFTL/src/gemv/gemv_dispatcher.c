/*
 * gemv_dispatcher.c
 *
 *  Created on: 2024. 12. 26.
 *      Author: hgjeong
 */

#include "xil_types.h"
#include "xil_printf.h"
#include "xtime_l.h"
#include "xparameters.h"
#include "stdio.h"
#include "xil_exception.h"
#include "xil_printf.h"
#include "stdint.h"

#include "../nvme/debug.h"
#include "../nvme/io_access.h"
#include "math.h"
#include "limits.h"

//#include "../nvme/nvme.h"
#include "gemv_dispatcher.h"
#include "../nvme/host_lld.h"
#include "../memory_map.h"
//#include "../request_format.h"
//#include "../ftl_config.h"
#include "npu_driver.h"

HOST_REQUEST_FOR_GEMV* gemvNandTable;
BUFFER_INFO_FOR_GEMV* gemvBufferTable;

void InitGemvTable()
{
	InitGemvCompletionTable();
	InitGemvBufferTable();

}

void InitGemvCompletionTable()
{
	gemvNandTable = (HOST_REQUEST_FOR_GEMV*)HOST_REQUEST_FOR_GEMV_ADDR;

	for(int i = 0; i < TOTAL_GEMV_HOST_REQ ; i++)
	{
		for(int j = 0; j < TOTAL_GEMV_NAND_REQ; j++)
		{
			gemvNandTable->hostReq[i].nandReq[j] = NAND_REQ_FOR_GEMV_NONE;
		}
		gemvNandTable->hostReq[i].reqCnt = 0;
	}
}

void InitGemvBufferTable()
{
	gemvBufferTable = (BUFFER_INFO_FOR_GEMV*)GEMV_BUFFER_TABLE_ADDR;
	gemvBufferTable->bufferSlotIdleCnt = MOE_BUFFER_SLOT_CNT;
	for(int i = 0; i < MOE_BUFFER_SLOT_CNT ; i++)
	{
		gemvBufferTable->bufferSlot[i].bufferState = BUFFER_STATE_EMPTY;
		gemvBufferTable->bufferSlot[i].weightLBA = 0;
		gemvBufferTable->bufferSlot[i].usageTime = 0;
		gemvBufferTable->bufferSlot[i].cmdSlotTag = 0;
	}

}

void gemv_dispatcher(unsigned int cmdSlotTag, unsigned int ifmapBufAddr, unsigned int ofmapBufAddr, unsigned int weightLogicalAddr)
{
	XTime tStart, tEnd;
	double elapsedTime;
	//llm_data_table();
	Weight_Buffer weightBuffer;
	weightBuffer = buffer_slot_manager(weightLogicalAddr);
	unsigned int weightBufferAddr = weightBuffer.address;
	unsigned int bufferHit = weightBuffer.hit;

	//Tensor tensor_info = llm_data_table(weightLogicalAddr);
	unsigned int weightSizeInByte = MOE_TENSOR_SIZE_IN_BYTE;
	//***********FLASH OPERATION!!***************
    XTime_GetTime(&tStart);

	if(!bufferHit)
		fetch_read_request(cmdSlotTag, weightLogicalAddr, weightSizeInByte, weightBufferAddr);
    XTime_GetTime(&tEnd);
    elapsedTime = (2 * (double)(tEnd - tStart) / (double)XPAR_CPU_CORTEXA9_CORE_CLOCK_FREQ_HZ) * 1000;
    printf("FLASH execution time: %f ms\r\n", elapsedTime);

	//***********NPU GEMV OPERATION!!************
    XTime_GetTime(&tStart);
	//NPU_GEMV_OPERATION(weightBufferAddr, IfmapAddr, TensorShape, Precision)
	fetch_npu_request(weightBufferAddr, ifmapBufAddr, ofmapBufAddr, 0);
    XTime_GetTime(&tEnd);
    elapsedTime = (2 * (double)(tEnd - tStart) / (double)XPAR_CPU_CORTEXA9_CORE_CLOCK_FREQ_HZ) * 1000;
    //printf("NPU execution time: %f ms\r\n", elapsedTime);

	/* weight, output activation print
    for (unsigned int addr = weightBufferAddr; addr < (weightBufferAddr + WEIGHT_SIZE); addr += 2)
	{
		uint16_t w = IO_READ16(addr);
		printf("Input Weight:      %d\r\n", ((w >> 12) & 0x0F));
		printf("Input Weight:      %d\r\n", ((w >> 8) & 0x0F));
		printf("Input Weight:      %d\r\n", ((w >> 4) & 0x0F));
		printf("Input Weight:      %d\r\n", (w & 0x0F));
	}

	for (unsigned int addr = ofmapBufAddr; addr < (ofmapBufAddr + DLA_PSUM_SIZE); addr += 2)
	{
		int16_t outputActivation = IO_READ16(addr);
		printf("Output Activation int16: %ld\r\n", outputActivation);
	}
	//test();
	 */
	gemvBufferTable->bufferSlot[weightBuffer.buffer_slot_tag].bufferState = BUFFER_STATE_READY;
	gemvBufferTable->bufferSlotIdleCnt++;
	set_auto_nvme_cpl(cmdSlotTag, 0, 0);
}


Weight_Buffer buffer_slot_manager(unsigned int weightAddr)
{
    for (int i = 0; i < MOE_BUFFER_SLOT_CNT; i++) {
    	gemvBufferTable->bufferSlot[i].usageTime++; // 모든 슬롯의 사용 시간 증가
    }

    Weight_Buffer weightBuffer;
    int buffer_slot_tag;
    int lruIndex = -1;

    // Buffer Hit!!
    for (buffer_slot_tag = 0; buffer_slot_tag < MOE_BUFFER_SLOT_CNT; buffer_slot_tag++) {
        if ((gemvBufferTable->bufferSlot[buffer_slot_tag].bufferState != BUFFER_STATE_EMPTY) && (gemvBufferTable->bufferSlot[buffer_slot_tag].weightLBA == weightAddr)) {
        	gemvBufferTable->bufferSlot[buffer_slot_tag].usageTime = 0; // 사용 시간 갱신
        	gemvBufferTable->bufferSlot[buffer_slot_tag].bufferState = BUFFER_STATE_BUSY;
        	gemvBufferTable->bufferSlotIdleCnt--;
            weightBuffer.address = WEIGHT_BUFFER_BASE_ADDR + buffer_slot_tag * MOE_TENSOR_SIZE_IN_BYTE;
            weightBuffer.hit = 1;
            weightBuffer.buffer_slot_tag = buffer_slot_tag;
            return weightBuffer;
        }
    }

    // Buffer Miss!! -> LRU Buffer Management
    unsigned int lruTime = 0;
    for (buffer_slot_tag = 0; buffer_slot_tag < MOE_BUFFER_SLOT_CNT; buffer_slot_tag++) {
        if (gemvBufferTable->bufferSlot[buffer_slot_tag].bufferState == 0) {
        	gemvBufferTable->bufferSlot[buffer_slot_tag].weightLBA = weightAddr;
        	gemvBufferTable->bufferSlot[buffer_slot_tag].usageTime = 0; // 새로 사용된 슬롯의 시간 초기화
        	gemvBufferTable->bufferSlot[buffer_slot_tag].bufferState = BUFFER_STATE_BUSY;
        	gemvBufferTable->bufferSlotIdleCnt--;
            weightBuffer.address = WEIGHT_BUFFER_BASE_ADDR + buffer_slot_tag * MOE_TENSOR_SIZE_IN_BYTE;
            weightBuffer.hit = 0;
            weightBuffer.buffer_slot_tag = buffer_slot_tag;
            return weightBuffer;
        }
        // LRU 슬롯 찾기
        if (gemvBufferTable->bufferSlot[buffer_slot_tag].usageTime > lruTime) {
        	lruTime = gemvBufferTable->bufferSlot[buffer_slot_tag].usageTime;
            lruIndex = buffer_slot_tag;
        }
    }
    buffer_slot_tag = lruIndex;
    // LRU 슬롯 대체
    gemvBufferTable->bufferSlot[buffer_slot_tag].weightLBA = weightAddr;   // 새로운 weight 주소로 교체
    gemvBufferTable->bufferSlot[buffer_slot_tag].usageTime = 0;            // 사용 시간 초기화
	gemvBufferTable->bufferSlot[buffer_slot_tag].bufferState = BUFFER_STATE_BUSY;
	gemvBufferTable->bufferSlotIdleCnt--;

	weightBuffer.address = WEIGHT_BUFFER_BASE_ADDR + lruIndex * MOE_TENSOR_SIZE_IN_BYTE;
	weightBuffer.hit = 0;
    weightBuffer.buffer_slot_tag = buffer_slot_tag;
    return weightBuffer;
}

//아직 안씀
Tensor llm_data_table(unsigned int weightAddr)
{
	//int logicalAddr;
	//int tensorShape;
	Tensor tensor;

	tensor.x_axis = 1024;
	tensor.y_axis = 1024;
	tensor.precision = 16;

	return tensor;
}

void fetch_read_request(unsigned int cmdSlotTag, unsigned int weightAddr, unsigned int weightSizeInByte, unsigned int weightBufferAddr)
{
	unsigned int reqSlotTag;
	unsigned int weightLBA = weightAddr / NVME_BLOCKS_PER_SLICE;
	unsigned int flash_read_request_cnt = weightSizeInByte / BYTES_PER_DATA_REGION_OF_NAND_ROW;
	if (weightSizeInByte % BYTES_PER_DATA_REGION_OF_NAND_ROW != 0)
		flash_read_request_cnt++;
	//flash_read_request_cnt = ceilf(c);
	for(int addrOffset = 0; addrOffset < flash_read_request_cnt; addrOffset++)
	{
		unsigned int PPA = logicalSliceMapPtr->logicalSlice[weightLBA].virtualSliceAddr;
		reqSlotTag = GetFromFreeReqQ();

		reqPoolPtr->reqPool[reqSlotTag].reqType = REQ_TYPE_NAND;
		reqPoolPtr->reqPool[reqSlotTag].reqCode = REQ_CODE_READ;
		reqPoolPtr->reqPool[reqSlotTag].nvmeCmdSlotTag = cmdSlotTag;
		reqPoolPtr->reqPool[reqSlotTag].logicalSliceAddr = weightLBA + addrOffset;
		reqPoolPtr->reqPool[reqSlotTag].reqOpt.dataBufFormat = REQ_OPT_DATA_BUF_ADDR; // REQ_OPT_DATA_BUF_ADDR 로 바꿔
		reqPoolPtr->reqPool[reqSlotTag].reqOpt.nandAddr = REQ_OPT_NAND_ADDR_VSA;
		reqPoolPtr->reqPool[reqSlotTag].reqOpt.nandEcc = REQ_OPT_NAND_ECC_ON;
		reqPoolPtr->reqPool[reqSlotTag].reqOpt.nandEccWarning = REQ_OPT_NAND_ECC_WARNING_OFF;
		reqPoolPtr->reqPool[reqSlotTag].reqOpt.rowAddrDependencyCheck = REQ_OPT_ROW_ADDR_DEPENDENCY_CHECK;
		reqPoolPtr->reqPool[reqSlotTag].reqOpt.blockSpace = REQ_OPT_BLOCK_SPACE_MAIN;
		reqPoolPtr->reqPool[reqSlotTag].reqOpt.gemvCmd = 1;
		reqPoolPtr->reqPool[reqSlotTag].dataBufInfo.addr = weightBufferAddr; //이거 쓸거면 entry 지워
		reqPoolPtr->reqPool[reqSlotTag].nandInfo.virtualSliceAddr = PPA; // LBA -> PPA

		SelectLowLevelReqQ(reqSlotTag);

		PushToGemvNandRequestTable(reqSlotTag);
	}

	//xil_printf("Enqueue GemvReq %d\r\n", cmdSlotTag);

	SyncAllLowLevelReqDone();
}

void PushToGemvNandRequestTable(unsigned int reqSlotTag)
{
	unsigned int hostReq = reqPoolPtr->reqPool[reqSlotTag].nvmeCmdSlotTag;
	unsigned int cnt = gemvNandTable->hostReq[hostReq].reqCnt;
	gemvNandTable->hostReq[hostReq].nandReq[cnt] = reqSlotTag;
	gemvNandTable->hostReq[hostReq].reqCnt++;
}

unsigned int CompletionGemvNandRequest(unsigned int reqSlotTag)
{
	unsigned int hostReq = reqPoolPtr->reqPool[reqSlotTag].nvmeCmdSlotTag;
	const unsigned int cnt = gemvNandTable->hostReq[hostReq].reqCnt;
	unsigned int returnValue = NAND_REQ_FOR_GEMV_RUNNING;

	if(reqPoolPtr->reqPool[reqSlotTag].reqOpt.gemvCmd == 0)
		return 0;

	if(cnt == 0)
	{
		xil_printf("There is no Gemv Nand requests\r\n");
		ASSERT(0);
	}

	for(int iter = cnt; iter >= 0; iter--)
	{
		if(reqSlotTag == gemvNandTable->hostReq[hostReq].nandReq[iter])
		{
			//완료된거 찾음
			gemvNandTable->hostReq[hostReq].nandReq[iter] = NAND_REQ_FOR_GEMV_NONE;
			reqPoolPtr->reqPool[reqSlotTag].reqOpt.gemvCmd = 0;
/*
			for(int j = iter; j < cnt; j++)
			{
				gemvNandTable->hostReq[hostReq].nandReq[j] = gemvNandTable->hostReq[hostReq].nandReq[j+1];
			}
*/
			gemvNandTable->hostReq[hostReq].reqCnt--;
			break;
		}
	}

	if(gemvNandTable->hostReq[hostReq].reqCnt == 0)
		returnValue = NAND_REQ_FOR_GEMV_DONE;

	return returnValue;
}
