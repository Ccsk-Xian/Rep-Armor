/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "memorymap.h"
#include "gpio.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include "network.h"
#include "usart.h"
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
/* Mean power during ai_network_run(), in mW. Set from the measured rail
   voltage/current for this image model; 0 prints NA in energy_est_mJ. */
#ifndef INFERENCE_POWER_MW
#define INFERENCE_POWER_MW 0U
#endif
#ifndef BENCH_IMAGE_COUNT
#define BENCH_IMAGE_COUNT 100U
#endif
#ifndef BENCH_WARMUP_COUNT
#define BENCH_WARMUP_COUNT 3U
#endif
#define BENCH_SEED 0xC0FFEE01U
#define SERIAL_CHUNK_BYTES 4096U
#define SERIAL_RX_TIMEOUT_MS 3000U
#define SERIAL_MAX_IMAGES 1000000U

#if BENCH_IMAGE_COUNT < 1
#error "The benchmark needs at least one measured image."
#endif

#if AI_NETWORK_IN_NUM != 1 || AI_NETWORK_OUT_NUM != 1 || \
    AI_NETWORK_IN_1_HEIGHT < 1 || AI_NETWORK_IN_1_WIDTH < 1 || \
    AI_NETWORK_IN_1_CHANNEL != 3 || \
    AI_NETWORK_IN_1_SIZE != AI_NETWORK_IN_1_HEIGHT * AI_NETWORK_IN_1_WIDTH * AI_NETWORK_IN_1_CHANNEL || \
    AI_NETWORK_IN_1_SIZE % 4 != 0 || \
    AI_NETWORK_IN_1_SIZE_BYTES < AI_NETWORK_IN_1_SIZE || \
    AI_NETWORK_OUT_1_SIZE_BYTES < AI_NETWORK_OUT_1_SIZE
#error "Image benchmark expects one HxWx3 input (element count a multiple of four) and one output."
#endif
/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

/* USER CODE BEGIN PV */
/* Reuse the Cube.AI activation pool, including its input/output storage. */
extern ai_handle data_activations0[];
static ai_handle image_network = AI_HANDLE_NULL;
static ai_buffer *image_input;
static ai_buffer *image_output;
static uint32_t image_maccs;
static char profile_line[256];
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MPU_Config(void);
/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
static void Profile_Print(const char *line)
{
  (void)HAL_UART_Transmit(&huart3, (const uint8_t *)line,
                          (uint16_t)strlen(line), 1000U);
}

static void Profile_Init(void)
{
  ai_network_report report;
  ai_error err = ai_network_create_and_init(&image_network, data_activations0, NULL);
  if (err.type != AI_ERROR_NONE || err.code != AI_ERROR_CODE_NONE)
  {
    (void)snprintf(profile_line, sizeof(profile_line), "# ERR init type=%u code=%u\r\n",
                   (unsigned)err.type, (unsigned)err.code);
    Profile_Print(profile_line);
    Error_Handler();
  }

  image_input = ai_network_inputs_get(image_network, NULL);
  image_output = ai_network_outputs_get(image_network, NULL);
  if (image_input == NULL || image_output == NULL ||
      image_input[0].data == NULL || image_output[0].data == NULL ||
      (image_input[0].format & AI_BUFFER_FMT_MASK) != AI_BUFFER_FORMAT_S8 ||
      (image_output[0].format & AI_BUFFER_FMT_MASK) != AI_BUFFER_FORMAT_S8 ||
      AI_BUFFER_META_INFO_INTQ_GET_SIZE(image_input[0].meta_info) != 1 ||
      AI_BUFFER_META_INFO_INTQ_GET_SIZE(image_output[0].meta_info) != 1 ||
      !ai_network_get_report(image_network, &report) ||
      report.n_macc == 0U || report.n_macc > UINT32_MAX / 2U)
  {
    Profile_Print("# ERR model_io_or_report\r\n");
    Error_Handler();
  }
  image_maccs = (uint32_t)report.n_macc;

  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0U;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  __DSB();
  __ISB();
  const uint32_t cycle_test = DWT->CYCCNT;
  __NOP();
  __NOP();
  if (SystemCoreClock == 0U || DWT->CYCCNT == cycle_test)
  {
    Profile_Print("# ERR dwt_counter_unavailable\r\n");
    Error_Handler();
  }

}

static void Profile_PrintFixedInfo(void)
{
  (void)snprintf(profile_line, sizeof(profile_line),
                 "# mode=fixed_random model=%s input=NHWC_INT8_1x%ux%ux%u images=%lu warmup=%lu "
                 "seed=0x%08lX core_hz=%lu power_mW=%lu\r\n",
                 AI_NETWORK_ORIGIN_MODEL_NAME,
                 (unsigned)AI_NETWORK_IN_1_HEIGHT, (unsigned)AI_NETWORK_IN_1_WIDTH,
                 (unsigned)AI_NETWORK_IN_1_CHANNEL,
                 (unsigned long)BENCH_IMAGE_COUNT, (unsigned long)BENCH_WARMUP_COUNT,
                 (unsigned long)BENCH_SEED,
                 (unsigned long)SystemCoreClock, (unsigned long)INFERENCE_POWER_MW);
  Profile_Print(profile_line);
}

static void Profile_FillImage(uint32_t image_index, bool warmup)
{
  /* Synthetic INT8 tensor, generated directly into the model input buffer.
     Each measured image has a repeatable seed independent of warm-up. */
  uint32_t state = BENCH_SEED ^ (image_index * 0x9E3779B9U);
  if (warmup)
    state ^= 0x80000000U;
  if (state == 0U)
    state = 1U;

  uint8_t *dst = (uint8_t *)image_input[0].data;
  for (uint32_t i = 0U; i < AI_NETWORK_IN_1_SIZE; i += 4U)
  {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    dst[i] = (uint8_t)state;
    dst[i + 1U] = (uint8_t)(state >> 8);
    dst[i + 2U] = (uint8_t)(state >> 16);
    dst[i + 3U] = (uint8_t)(state >> 24);
  }
  /* Cube.AI may reserve extra bytes for optimized kernels; these are not pixels. */
  memset(dst + AI_NETWORK_IN_1_SIZE, 0, AI_NETWORK_IN_1_SIZE_BYTES - AI_NETWORK_IN_1_SIZE);
}

static uint32_t Profile_RunImage(uint32_t image_index, bool warmup, int32_t label,
                                 uint32_t *correct)
{
  if (label < 0)
    Profile_FillImage(image_index, warmup);

  /* Only time the model: exclude input preparation, UART and argmax. */
  const uint32_t start_ms = HAL_GetTick();
  const uint32_t start_cycles = DWT->CYCCNT;
  const ai_i32 batches = ai_network_run(image_network, image_input, image_output);
  const uint32_t cycles = DWT->CYCCNT - start_cycles;
  const uint32_t elapsed_ms = HAL_GetTick() - start_ms;
  if (batches != 1)
  {
    ai_error err = ai_network_get_error(image_network);
    (void)snprintf(profile_line, sizeof(profile_line),
                   "# ERR phase=%s image=%lu run type=%u code=%u\r\n",
                   warmup ? "warmup" : "measure", (unsigned long)image_index,
                   (unsigned)err.type, (unsigned)err.code);
    Profile_Print(profile_line);
    Error_Handler();
    return 0U;
  }
  /* The uint32_t subtraction handles a rollover, but not a full period. */
  if (cycles == 0U || ((uint64_t)elapsed_ms + 1U) * SystemCoreClock >=
                       ((uint64_t)UINT32_MAX + 1U) * 1000U)
  {
    Profile_Print("# ERR inference_cycle_count_out_of_range\r\n");
    Error_Handler();
    return 0U;
  }

  const uint32_t time_us = (uint32_t)(((uint64_t)cycles * 1000000U +
                                       SystemCoreClock / 2U) / SystemCoreClock);
  if (warmup)
    return time_us;

  const int8_t *scores = (const int8_t *)image_output[0].data;
  unsigned top1 = 0U;
  for (unsigned i = 1U; i < AI_NETWORK_OUT_1_SIZE; ++i)
  {
    /* The current output uses a single scale/zero point for all classes. */
    if (scores[i] > scores[top1])
    {
      top1 = i;
    }
  }

  const uint32_t ops_equiv = 2U * image_maccs;
  const uint64_t rate_div = (uint64_t)cycles * 1000000U;
  const unsigned long gmaccs_milli =
      (unsigned long)(((uint64_t)image_maccs * SystemCoreClock + rate_div / 2U) / rate_div);
  const unsigned long gops_milli =
      (unsigned long)(((uint64_t)ops_equiv * SystemCoreClock + rate_div / 2U) / rate_div);
  char energy[32] = "NA";
  if (INFERENCE_POWER_MW > 0U)
  {
    const uint64_t energy_uj = ((uint64_t)INFERENCE_POWER_MW * time_us + 500U) / 1000U;
    (void)snprintf(energy, sizeof(energy), "%lu.%03lu",
                   (unsigned long)(energy_uj / 1000U), (unsigned long)(energy_uj % 1000U));
  }

  char prefix[64];
  if (label >= 0)
  {
    const unsigned hit = (top1 == (unsigned)label) ? 1U : 0U;
    *correct += hit;
    (void)snprintf(prefix, sizeof(prefix), "R,%lu,%ld,%u,%u,",
                   (unsigned long)image_index, (long)label, top1, hit);
  }
  else
  {
    (void)snprintf(prefix, sizeof(prefix), "%lu,%u,", (unsigned long)image_index, top1);
  }
  (void)snprintf(profile_line, sizeof(profile_line),
                 "%s%lu.%03lu,%lu,%lu,%lu,%lu.%03lu,%lu.%03lu,%s\r\n",
                 prefix, (unsigned long)(time_us / 1000U),
                 (unsigned long)(time_us % 1000U), (unsigned long)cycles,
                 (unsigned long)image_maccs, (unsigned long)ops_equiv,
                 gmaccs_milli / 1000UL, gmaccs_milli % 1000UL,
                 gops_milli / 1000UL, gops_milli % 1000UL, energy);
  Profile_Print(profile_line);
  return time_us;
}

static void Profile_RunBenchmark(void)
{
  uint64_t total_us = 0U;
  uint32_t min_us = UINT32_MAX;
  uint32_t max_us = 0U;

  Profile_PrintFixedInfo();
  for (uint32_t i = 1U; i <= BENCH_WARMUP_COUNT; ++i)
    (void)Profile_RunImage(i, true, -1, NULL);

  Profile_Print("image,top1,time_ms,cycles,MACCs,OPS_eq_2xMAC,"
                "GMACC_per_s,GOPS_eq,energy_est_mJ\r\n");
  for (uint32_t i = 1U; i <= BENCH_IMAGE_COUNT; ++i)
  {
    const uint32_t time_us = Profile_RunImage(i, false, -1, NULL);
    total_us += time_us;
    if (time_us < min_us)
      min_us = time_us;
    if (time_us > max_us)
      max_us = time_us;
  }

  const unsigned long mean_us =
      (unsigned long)((total_us + BENCH_IMAGE_COUNT / 2U) / BENCH_IMAGE_COUNT);
  (void)snprintf(profile_line, sizeof(profile_line),
                 "# done images=%lu mean_ms=%lu.%03lu min_ms=%lu.%03lu max_ms=%lu.%03lu\r\n",
                 (unsigned long)BENCH_IMAGE_COUNT, mean_us / 1000UL, mean_us % 1000UL,
                 (unsigned long)(min_us / 1000U), (unsigned long)(min_us % 1000U),
                 (unsigned long)(max_us / 1000U), (unsigned long)(max_us % 1000U));
  Profile_Print(profile_line);
}

static void Serial_PrintInfo(void)
{
  const ai_buffer_meta_info *meta = image_input[0].meta_info;
  const float scale = AI_BUFFER_META_INFO_INTQ_GET_SCALE(meta, 0);
  const int zero = (int)AI_BUFFER_META_INFO_INTQ_GET_ZEROPOINT(meta, 0);
  uint32_t bits;
  memcpy(&bits, &scale, sizeof(bits));
  (void)snprintf(profile_line, sizeof(profile_line),
                 "INFO,1,%u,%u,%u,%lu,%u,%lu,%08lX,%d,%lu,%s\r\n",
                 (unsigned)AI_NETWORK_IN_1_HEIGHT, (unsigned)AI_NETWORK_IN_1_WIDTH,
                 (unsigned)AI_NETWORK_IN_1_CHANNEL, (unsigned long)AI_NETWORK_IN_1_SIZE,
                 (unsigned)AI_NETWORK_OUT_1_SIZE, (unsigned long)image_maccs,
                 (unsigned long)bits, zero, (unsigned long)INFERENCE_POWER_MW,
                 AI_NETWORK_ORIGIN_MODEL_NAME);
  Profile_Print(profile_line);
}

static void Serial_Read(uint8_t *dst, size_t size)
{
  while (size)
  {
    const uint16_t chunk = (uint16_t)(size > SERIAL_CHUNK_BYTES ? SERIAL_CHUNK_BYTES : size);
    if (HAL_UART_Receive(&huart3, dst, chunk, SERIAL_RX_TIMEOUT_MS) != HAL_OK ||
        __HAL_UART_GET_FLAG(&huart3, UART_FLAG_ORE))
    {
      Profile_Print("ERR,receive_reset_required\r\n");
      Error_Handler();
    }
    dst += chunk;
    size -= chunk;
  }
}

static uint32_t Serial_DecodeU32(const uint8_t *p)
{
  return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint32_t Serial_CRC32(uint32_t state, const uint8_t *data, size_t size)
{
  for (size_t i = 0; i < size; ++i)
  {
    state ^= data[i];
    for (unsigned bit = 0; bit < 8U; ++bit)
      state = (state >> 1) ^ ((state & 1U) ? 0xEDB88320U : 0U);
  }
  return state;
}

static void Serial_RunLabeled(void)
{
  uint8_t count_bytes[4];
  Serial_Read(count_bytes, sizeof(count_bytes));
  const uint32_t count = Serial_DecodeU32(count_bytes);
  if (count == 0U || count > SERIAL_MAX_IMAGES)
  {
    Profile_Print("ERR,count_out_of_range\r\n");
    return;
  }
  for (uint32_t i = 1U; i <= BENCH_WARMUP_COUNT; ++i)
    (void)Profile_RunImage(i, true, -1, NULL);
  (void)snprintf(profile_line, sizeof(profile_line), "START,%lu\r\n", (unsigned long)count);
  Profile_Print(profile_line);

  uint32_t correct = 0U, min_us = UINT32_MAX, max_us = 0U;
  uint64_t total_us = 0U;
  for (uint32_t i = 1U; i <= count; ++i)
  {
    uint8_t command, header[12];
    if (HAL_UART_Receive(&huart3, &command, 1U, HAL_MAX_DELAY) != HAL_OK || command != 'F')
    {
      Profile_Print("ERR,expected_frame_reset_required\r\n");
      Error_Handler();
    }
    Serial_Read(header, sizeof(header));
    const uint32_t label = Serial_DecodeU32(header + 4);
    if (Serial_DecodeU32(header) != i || label >= AI_NETWORK_OUT_1_SIZE)
    {
      Profile_Print("ERR,frame_index_or_label_reset_required\r\n");
      Error_Handler();
    }
    (void)snprintf(profile_line, sizeof(profile_line), "READY,%lu\r\n", (unsigned long)i);
    Profile_Print(profile_line);
    uint8_t *dst = (uint8_t *)image_input[0].data;
    Serial_Read(dst, AI_NETWORK_IN_1_SIZE);
    uint32_t crc = Serial_CRC32(UINT32_MAX, header, 8U);
    crc = Serial_CRC32(crc, dst, AI_NETWORK_IN_1_SIZE) ^ UINT32_MAX;
    if (crc != Serial_DecodeU32(header + 8))
    {
      Profile_Print("ERR,crc_mismatch_reset_required\r\n");
      Error_Handler();
    }
    memset(dst + AI_NETWORK_IN_1_SIZE, 0, AI_NETWORK_IN_1_SIZE_BYTES - AI_NETWORK_IN_1_SIZE);
    const uint32_t time_us = Profile_RunImage(i, false, (int32_t)label, &correct);
    total_us += time_us;
    if (time_us < min_us) min_us = time_us;
    if (time_us > max_us) max_us = time_us;
  }

  const unsigned long mean = (unsigned long)((total_us + count / 2U) / count);
  const unsigned long pct = (unsigned long)(((uint64_t)correct * 100000U + count / 2U) / count);
  char energy[32] = "NA";
  if (INFERENCE_POWER_MW > 0U)
  {
    const uint64_t denom = (uint64_t)count * 1000U;
    const uint64_t uj = (total_us * INFERENCE_POWER_MW + denom / 2U) / denom;
    (void)snprintf(energy, sizeof(energy), "%lu.%03lu",
                   (unsigned long)(uj / 1000U), (unsigned long)(uj % 1000U));
  }
  (void)snprintf(profile_line, sizeof(profile_line),
                 "SUMMARY,%lu,%lu,%lu.%03lu,%lu.%03lu,%lu.%03lu,%lu.%03lu,%lu,%s\r\n",
                 (unsigned long)count, (unsigned long)correct, pct / 1000UL, pct % 1000UL,
                 mean / 1000UL, mean % 1000UL,
                 (unsigned long)(min_us / 1000U), (unsigned long)(min_us % 1000U),
                 (unsigned long)(max_us / 1000U), (unsigned long)(max_us % 1000U),
                 (unsigned long)image_maccs, energy);
  Profile_Print(profile_line);
}
/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MPU Configuration--------------------------------------------------------*/
  MPU_Config();

  /* Enable the CPU Cache */

  /* Enable I-Cache---------------------------------------------------------*/
  SCB_EnableICache();

  /* Enable D-Cache---------------------------------------------------------*/
  SCB_EnableDCache();

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  /* USER CODE BEGIN 2 */
  /* USART3 serves both the labeled evaluation and the fixed-random benchmark. */
  MX_USART3_UART_Init();
  HAL_Delay(1000U);
  Profile_Init();
  Profile_Print("# UART_EVAL ready; I=info B=fixed_random\r\n");
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
    uint8_t command;
    if (HAL_UART_Receive(&huart3, &command, 1U, HAL_MAX_DELAY) == HAL_OK)
    {
      if (command == 'I') Serial_PrintInfo();
      else if (command == 'S') Serial_RunLabeled();
      else if (command == 'B') Profile_RunBenchmark();
    }
    else
    {
      __HAL_UART_CLEAR_OREFLAG(&huart3);
    }
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /*AXI clock gating */
  RCC->CKGAENR = 0xFFFFFFFF;

  /** Supply configuration update enable
  */
  HAL_PWREx_ConfigSupply(PWR_DIRECT_SMPS_SUPPLY);

  /** Configure the main internal regulator output voltage
  */
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE0);

  while(!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY)) {}

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_BYPASS;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLM = 1;
  RCC_OscInitStruct.PLL.PLLN = 70;
  RCC_OscInitStruct.PLL.PLLP = 2;
  RCC_OscInitStruct.PLL.PLLQ = 8;
  RCC_OscInitStruct.PLL.PLLR = 2;
  RCC_OscInitStruct.PLL.PLLRGE = RCC_PLL1VCIRANGE_3;
  RCC_OscInitStruct.PLL.PLLVCOSEL = RCC_PLL1VCOWIDE;
  RCC_OscInitStruct.PLL.PLLFRACN = 0;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2
                              |RCC_CLOCKTYPE_D3PCLK1|RCC_CLOCKTYPE_D1PCLK1;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.SYSCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_HCLK_DIV1;
  RCC_ClkInitStruct.APB3CLKDivider = RCC_APB3_DIV2;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_APB1_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_APB2_DIV2;
  RCC_ClkInitStruct.APB4CLKDivider = RCC_APB4_DIV2;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_6) != HAL_OK)
  {
    Error_Handler();
  }
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

 /* MPU Configuration */

void MPU_Config(void)
{
  MPU_Region_InitTypeDef MPU_InitStruct = {0};

  /* Disables the MPU */
  HAL_MPU_Disable();

  /** Initializes and configures the Region and the memory to be protected
  */
  MPU_InitStruct.Enable = MPU_REGION_ENABLE;
  MPU_InitStruct.Number = MPU_REGION_NUMBER0;
  MPU_InitStruct.BaseAddress = 0x0;
  MPU_InitStruct.Size = MPU_REGION_SIZE_4GB;
  MPU_InitStruct.SubRegionDisable = 0x87;
  MPU_InitStruct.TypeExtField = MPU_TEX_LEVEL0;
  MPU_InitStruct.AccessPermission = MPU_REGION_NO_ACCESS;
  MPU_InitStruct.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
  MPU_InitStruct.IsShareable = MPU_ACCESS_SHAREABLE;
  MPU_InitStruct.IsCacheable = MPU_ACCESS_NOT_CACHEABLE;
  MPU_InitStruct.IsBufferable = MPU_ACCESS_NOT_BUFFERABLE;

  HAL_MPU_ConfigRegion(&MPU_InitStruct);
  /* Enables the MPU */
  HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);

}

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}

#ifdef  USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
