/**
  ******************************************************************************
  * @file    network.c
  * @author  AST Embedded Analytics Research Platform
  * @date    2026-12-05T15:42:28+0800
  * @brief   AI Tool Automatic Code Generator for Embedded NN computing
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  ******************************************************************************
  */


#include "network.h"
#include "network_data.h"

#include "ai_platform.h"
#include "ai_platform_interface.h"
#include "ai_math_helpers.h"

#include "core_common.h"
#include "core_convert.h"

#include "layers.h"



#undef AI_NET_OBJ_INSTANCE
#define AI_NET_OBJ_INSTANCE g_network
 
#undef AI_NETWORK_MODEL_SIGNATURE
#define AI_NETWORK_MODEL_SIGNATURE     "0xa9e2e43de3ce21e52c625615f88005af"

#ifndef AI_TOOLS_REVISION_ID
#define AI_TOOLS_REVISION_ID     ""
#endif

#undef AI_TOOLS_DATE_TIME
#define AI_TOOLS_DATE_TIME   "2026-12-05T15:42:28+0800"

#undef AI_TOOLS_COMPILE_TIME
#define AI_TOOLS_COMPILE_TIME    __DATE__ " " __TIME__

#undef AI_NETWORK_N_BATCHES
#define AI_NETWORK_N_BATCHES         (1)

static ai_ptr g_network_activations_map[1] = AI_C_ARRAY_INIT;
static ai_ptr g_network_weights_map[1] = AI_C_ARRAY_INIT;



/**  Array declarations section  **********************************************/
/* Array#0 */
AI_ARRAY_OBJ_DECLARE(
  serving_default_input0_output_array, AI_ARRAY_FORMAT_S8|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 150529, AI_STATIC)

/* Array#1 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 150528, AI_STATIC)

/* Array#2 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_2_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 150529, AI_STATIC)

/* Array#3 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_4_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 263424, AI_STATIC)

/* Array#4 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_5_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 263424, AI_STATIC)

/* Array#5 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_6_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 263424, AI_STATIC)

/* Array#6 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_8_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 272916, AI_STATIC)

/* Array#7 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_8_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 263424, AI_STATIC)

/* Array#8 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_9_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 125440, AI_STATIC)

/* Array#9 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_10_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 752640, AI_STATIC)

/* Array#10 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_11_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 752640, AI_STATIC)

/* Array#11 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_13_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 779760, AI_STATIC)

/* Array#12 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_13_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 188160, AI_STATIC)

/* Array#13 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_14_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 47040, AI_STATIC)

/* Array#14 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_15_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 282240, AI_STATIC)

/* Array#15 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_16_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 282240, AI_STATIC)

/* Array#16 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_18_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 302760, AI_STATIC)

/* Array#17 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_18_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 282240, AI_STATIC)

/* Array#18 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_19_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 47040, AI_STATIC)

/* Array#19 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_20_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 47040, AI_STATIC)

/* Array#20 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_21_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 282240, AI_STATIC)

/* Array#21 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_22_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 282240, AI_STATIC)

/* Array#22 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_24_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 302760, AI_STATIC)

/* Array#23 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_24_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 70560, AI_STATIC)

/* Array#24 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_25_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 16464, AI_STATIC)

/* Array#25 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_26_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 98784, AI_STATIC)

/* Array#26 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_27_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 98784, AI_STATIC)

/* Array#27 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_29_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 113400, AI_STATIC)

/* Array#28 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_29_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 98784, AI_STATIC)

/* Array#29 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_30_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 16464, AI_STATIC)

/* Array#30 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_31_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 16464, AI_STATIC)

/* Array#31 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_32_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 98784, AI_STATIC)

/* Array#32 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_33_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 98784, AI_STATIC)

/* Array#33 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_35_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 113400, AI_STATIC)

/* Array#34 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_35_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 98784, AI_STATIC)

/* Array#35 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_36_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 16464, AI_STATIC)

/* Array#36 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_37_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 16464, AI_STATIC)

/* Array#37 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_38_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 98784, AI_STATIC)

/* Array#38 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_39_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 98784, AI_STATIC)

/* Array#39 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_41_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 113400, AI_STATIC)

/* Array#40 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_41_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 24696, AI_STATIC)

/* Array#41 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_42_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 8232, AI_STATIC)

/* Array#42 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_43_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#43 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_44_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#44 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_46_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64512, AI_STATIC)

/* Array#45 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_46_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#46 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_47_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 8232, AI_STATIC)

/* Array#47 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_48_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 8232, AI_STATIC)

/* Array#48 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_49_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#49 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_50_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#50 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_52_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64512, AI_STATIC)

/* Array#51 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_52_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#52 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_53_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 8232, AI_STATIC)

/* Array#53 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_54_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 8232, AI_STATIC)

/* Array#54 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_55_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#55 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_56_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#56 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_58_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64512, AI_STATIC)

/* Array#57 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_58_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#58 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_59_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 8232, AI_STATIC)

/* Array#59 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_60_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 8232, AI_STATIC)

/* Array#60 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_61_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#61 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_62_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#62 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_64_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64512, AI_STATIC)

/* Array#63 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_64_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 49392, AI_STATIC)

/* Array#64 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_65_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 12348, AI_STATIC)

/* Array#65 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_66_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 74088, AI_STATIC)

/* Array#66 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_67_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 74088, AI_STATIC)

/* Array#67 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_69_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 96768, AI_STATIC)

/* Array#68 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_69_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 74088, AI_STATIC)

/* Array#69 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_70_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 12348, AI_STATIC)

/* Array#70 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_71_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 12348, AI_STATIC)

/* Array#71 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_72_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 74088, AI_STATIC)

/* Array#72 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_73_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 74088, AI_STATIC)

/* Array#73 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_75_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 96768, AI_STATIC)

/* Array#74 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_75_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 74088, AI_STATIC)

/* Array#75 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_76_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 12348, AI_STATIC)

/* Array#76 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_77_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 12348, AI_STATIC)

/* Array#77 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_78_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 74088, AI_STATIC)

/* Array#78 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_79_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 74088, AI_STATIC)

/* Array#79 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_81_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 96768, AI_STATIC)

/* Array#80 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_81_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 18522, AI_STATIC)

/* Array#81 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_82_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5145, AI_STATIC)

/* Array#82 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_83_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 30870, AI_STATIC)

/* Array#83 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_84_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 30870, AI_STATIC)

/* Array#84 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_86_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 51030, AI_STATIC)

/* Array#85 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_86_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 30870, AI_STATIC)

/* Array#86 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_87_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5145, AI_STATIC)

/* Array#87 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_88_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5145, AI_STATIC)

/* Array#88 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_89_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 30870, AI_STATIC)

/* Array#89 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_90_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 30870, AI_STATIC)

/* Array#90 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_92_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 51030, AI_STATIC)

/* Array#91 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_92_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 30870, AI_STATIC)

/* Array#92 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_93_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5145, AI_STATIC)

/* Array#93 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_94_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5145, AI_STATIC)

/* Array#94 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_95_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 30870, AI_STATIC)

/* Array#95 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_96_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 30870, AI_STATIC)

/* Array#96 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_98_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 51030, AI_STATIC)

/* Array#97 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_98_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 30870, AI_STATIC)

/* Array#98 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_99_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 10339, AI_STATIC)

/* Array#99 */
AI_ARRAY_OBJ_DECLARE(
  pool_100_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 211, AI_STATIC)

/* Array#100 */
AI_ARRAY_OBJ_DECLARE(
  gemm_101_output_array, AI_ARRAY_FORMAT_S8|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 100, AI_STATIC)

/* Array#101 */
AI_ARRAY_OBJ_DECLARE(
  onnx_tf_prefix__model_conv1_Divonnx_tf_prefix__model_conv1_Constant_4D_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1, AI_STATIC)

/* Array#102 */
AI_ARRAY_OBJ_DECLARE(
  onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1, AI_STATIC)

/* Array#103 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 441, AI_STATIC)

/* Array#104 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 3, AI_STATIC)

/* Array#105 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_4_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 567, AI_STATIC)

/* Array#106 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_4_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 21, AI_STATIC)

/* Array#107 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_5_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 441, AI_STATIC)

/* Array#108 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_5_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 21, AI_STATIC)

/* Array#109 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_8_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 189, AI_STATIC)

/* Array#110 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_8_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 21, AI_STATIC)

/* Array#111 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_9_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 210, AI_STATIC)

/* Array#112 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_9_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 10, AI_STATIC)

/* Array#113 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_10_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 600, AI_STATIC)

/* Array#114 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_10_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 60, AI_STATIC)

/* Array#115 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_13_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 540, AI_STATIC)

/* Array#116 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_13_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 60, AI_STATIC)

/* Array#117 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_14_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 900, AI_STATIC)

/* Array#118 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_14_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 15, AI_STATIC)

/* Array#119 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_15_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1350, AI_STATIC)

/* Array#120 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_15_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 90, AI_STATIC)

/* Array#121 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_18_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 810, AI_STATIC)

/* Array#122 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_18_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 90, AI_STATIC)

/* Array#123 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_19_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1350, AI_STATIC)

/* Array#124 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_19_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 15, AI_STATIC)

/* Array#125 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_21_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1350, AI_STATIC)

/* Array#126 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_21_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 90, AI_STATIC)

/* Array#127 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_24_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 810, AI_STATIC)

/* Array#128 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_24_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 90, AI_STATIC)

/* Array#129 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_25_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1890, AI_STATIC)

/* Array#130 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_25_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 21, AI_STATIC)

/* Array#131 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_26_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2646, AI_STATIC)

/* Array#132 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_26_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 126, AI_STATIC)

/* Array#133 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_29_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1134, AI_STATIC)

/* Array#134 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_29_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 126, AI_STATIC)

/* Array#135 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_30_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2646, AI_STATIC)

/* Array#136 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_30_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 21, AI_STATIC)

/* Array#137 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_32_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2646, AI_STATIC)

/* Array#138 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_32_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 126, AI_STATIC)

/* Array#139 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_35_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1134, AI_STATIC)

/* Array#140 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_35_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 126, AI_STATIC)

/* Array#141 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_36_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2646, AI_STATIC)

/* Array#142 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_36_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 21, AI_STATIC)

/* Array#143 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_38_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2646, AI_STATIC)

/* Array#144 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_38_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 126, AI_STATIC)

/* Array#145 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_41_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1134, AI_STATIC)

/* Array#146 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_41_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 126, AI_STATIC)

/* Array#147 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_42_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5292, AI_STATIC)

/* Array#148 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_42_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 42, AI_STATIC)

/* Array#149 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_43_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 10584, AI_STATIC)

/* Array#150 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_43_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 252, AI_STATIC)

/* Array#151 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_46_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2268, AI_STATIC)

/* Array#152 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_46_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 252, AI_STATIC)

/* Array#153 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_47_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 10584, AI_STATIC)

/* Array#154 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_47_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 42, AI_STATIC)

/* Array#155 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_49_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 10584, AI_STATIC)

/* Array#156 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_49_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 252, AI_STATIC)

/* Array#157 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_52_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2268, AI_STATIC)

/* Array#158 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_52_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 252, AI_STATIC)

/* Array#159 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_53_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 10584, AI_STATIC)

/* Array#160 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_53_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 42, AI_STATIC)

/* Array#161 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_55_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 10584, AI_STATIC)

/* Array#162 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_55_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 252, AI_STATIC)

/* Array#163 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_58_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2268, AI_STATIC)

/* Array#164 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_58_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 252, AI_STATIC)

/* Array#165 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_59_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 10584, AI_STATIC)

/* Array#166 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_59_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 42, AI_STATIC)

/* Array#167 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_61_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 10584, AI_STATIC)

/* Array#168 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_61_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 252, AI_STATIC)

/* Array#169 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_64_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2268, AI_STATIC)

/* Array#170 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_64_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 252, AI_STATIC)

/* Array#171 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_65_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 15876, AI_STATIC)

/* Array#172 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_65_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 63, AI_STATIC)

/* Array#173 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_66_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 23814, AI_STATIC)

/* Array#174 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_66_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 378, AI_STATIC)

/* Array#175 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_69_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3402, AI_STATIC)

/* Array#176 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_69_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 378, AI_STATIC)

/* Array#177 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_70_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 23814, AI_STATIC)

/* Array#178 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_70_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 63, AI_STATIC)

/* Array#179 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_72_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 23814, AI_STATIC)

/* Array#180 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_72_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 378, AI_STATIC)

/* Array#181 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_75_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3402, AI_STATIC)

/* Array#182 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_75_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 378, AI_STATIC)

/* Array#183 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_76_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 23814, AI_STATIC)

/* Array#184 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_76_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 63, AI_STATIC)

/* Array#185 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_78_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 23814, AI_STATIC)

/* Array#186 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_78_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 378, AI_STATIC)

/* Array#187 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_81_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3402, AI_STATIC)

/* Array#188 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_81_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 378, AI_STATIC)

/* Array#189 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_82_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 39690, AI_STATIC)

/* Array#190 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_82_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 105, AI_STATIC)

/* Array#191 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_83_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 66150, AI_STATIC)

/* Array#192 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_83_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 630, AI_STATIC)

/* Array#193 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_86_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5670, AI_STATIC)

/* Array#194 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_86_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 630, AI_STATIC)

/* Array#195 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_87_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 66150, AI_STATIC)

/* Array#196 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_87_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 105, AI_STATIC)

/* Array#197 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_89_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 66150, AI_STATIC)

/* Array#198 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_89_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 630, AI_STATIC)

/* Array#199 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_92_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5670, AI_STATIC)

/* Array#200 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_92_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 630, AI_STATIC)

/* Array#201 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_93_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 66150, AI_STATIC)

/* Array#202 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_93_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 105, AI_STATIC)

/* Array#203 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_95_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 66150, AI_STATIC)

/* Array#204 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_95_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 630, AI_STATIC)

/* Array#205 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_98_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 5670, AI_STATIC)

/* Array#206 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_98_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 630, AI_STATIC)

/* Array#207 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_99_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 132930, AI_STATIC)

/* Array#208 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_99_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 211, AI_STATIC)

/* Array#209 */
AI_ARRAY_OBJ_DECLARE(
  gemm_101_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 21100, AI_STATIC)

/* Array#210 */
AI_ARRAY_OBJ_DECLARE(
  gemm_101_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 100, AI_STATIC)

/* Array#211 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1512, AI_STATIC)

/* Array#212 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_4_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1536, AI_STATIC)

/* Array#213 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_5_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 294, AI_STATIC)

/* Array#214 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_8_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 778, AI_STATIC)

/* Array#215 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_9_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 184, AI_STATIC)

/* Array#216 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_10_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 640, AI_STATIC)

/* Array#217 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_13_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2221, AI_STATIC)

/* Array#218 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_14_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 390, AI_STATIC)

/* Array#219 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_15_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 960, AI_STATIC)

/* Array#220 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_18_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3331, AI_STATIC)

/* Array#221 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_19_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 510, AI_STATIC)

/* Array#222 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_21_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 960, AI_STATIC)

/* Array#223 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_24_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3331, AI_STATIC)

/* Array#224 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_25_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 570, AI_STATIC)

/* Array#225 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_26_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1344, AI_STATIC)

/* Array#226 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_29_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4663, AI_STATIC)

/* Array#227 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_30_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 714, AI_STATIC)

/* Array#228 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_32_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1344, AI_STATIC)

/* Array#229 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_35_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4663, AI_STATIC)

/* Array#230 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_36_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 714, AI_STATIC)

/* Array#231 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_38_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1344, AI_STATIC)

/* Array#232 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_41_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4663, AI_STATIC)

/* Array#233 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_42_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 924, AI_STATIC)

/* Array#234 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_43_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2688, AI_STATIC)

/* Array#235 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_46_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 9325, AI_STATIC)

/* Array#236 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_47_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1428, AI_STATIC)

/* Array#237 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_49_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2688, AI_STATIC)

/* Array#238 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_52_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 9325, AI_STATIC)

/* Array#239 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_53_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1428, AI_STATIC)

/* Array#240 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_55_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2688, AI_STATIC)

/* Array#241 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_58_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 9325, AI_STATIC)

/* Array#242 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_59_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1428, AI_STATIC)

/* Array#243 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_61_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2688, AI_STATIC)

/* Array#244 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_64_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 9325, AI_STATIC)

/* Array#245 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_65_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1638, AI_STATIC)

/* Array#246 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_66_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4032, AI_STATIC)

/* Array#247 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_69_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 13987, AI_STATIC)

/* Array#248 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_70_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2142, AI_STATIC)

/* Array#249 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_72_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4032, AI_STATIC)

/* Array#250 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_75_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 13987, AI_STATIC)

/* Array#251 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_76_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2142, AI_STATIC)

/* Array#252 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_78_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4032, AI_STATIC)

/* Array#253 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_81_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 13987, AI_STATIC)

/* Array#254 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_82_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2562, AI_STATIC)

/* Array#255 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_83_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 6720, AI_STATIC)

/* Array#256 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_86_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 23311, AI_STATIC)

/* Array#257 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_87_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3570, AI_STATIC)

/* Array#258 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_89_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 6720, AI_STATIC)

/* Array#259 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_92_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 23311, AI_STATIC)

/* Array#260 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_93_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3570, AI_STATIC)

/* Array#261 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_95_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 6720, AI_STATIC)

/* Array#262 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_98_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 23311, AI_STATIC)

/* Array#263 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_99_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4630, AI_STATIC)

/* Array#264 */
AI_ARRAY_OBJ_DECLARE(
  gemm_101_scratch0_array, AI_ARRAY_FORMAT_S16,
  NULL, NULL, 211, AI_STATIC)

/**  Array metadata declarations section  *************************************/
/* Int quant #0 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_10_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.08198125660419464f),
    AI_PACK_INTQ_ZP(1)))

/* Int quant #1 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_10_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 60,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0015762501861900091f, 0.0021742365788668394f, 0.004327288828790188f, 0.00668711494654417f, 0.002043838379904628f, 0.0025239300448447466f, 0.003060297342017293f, 0.0017010446172207594f, 0.0041503324173390865f, 0.0017599350539967418f, 0.0026447304990142584f, 0.00860186479985714f, 0.0032031869050115347f, 0.0036214508581906557f, 0.008021965622901917f, 0.0024415506049990654f, 0.008200463838875294f, 0.010085789486765862f, 0.004811133723706007f, 0.0027447137981653214f, 0.006169099826365709f, 0.003062753938138485f, 0.0037447975482791662f, 0.008300313726067543f, 0.005729656666517258f, 0.010492881760001183f, 0.002664740663021803f, 0.00221628719009459f, 0.005248479079455137f, 0.002598048420622945f, 0.0016663030255585909f, 0.004883762914687395f, 0.008362701162695885f, 0.00976766087114811f, 0.0034965479280799627f, 0.005478884093463421f, 0.005621208809316158f, 0.004238045308738947f, 0.0046462793834507465f, 0.0033318817149847746f, 0.004097542725503445f, 0.0025854362174868584f, 0.0037405677139759064f, 0.006185445934534073f, 0.0015325526474043727f, 0.00544927129521966f, 0.0015202985377982259f, 0.007997950538992882f, 0.004475955385714769f, 0.0021091809030622244f, 0.010751509107649326f, 0.006523754447698593f, 0.004374583717435598f, 0.003349666018038988f, 0.0069792200811207294f, 0.0071217892691493034f, 0.0019945523235946894f, 0.0025586660485714674f, 0.003942010458558798f, 0.002089327434077859f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #2 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_13_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.009759156964719296f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #3 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_13_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.008101058192551136f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #4 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_13_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 60,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.018275128677487373f, 0.013153270818293095f, 0.006848175078630447f, 0.003141361055895686f, 0.0053201718255877495f, 0.013456553220748901f, 0.014146163128316402f, 0.01409940142184496f, 0.006794662214815617f, 0.02935907244682312f, 0.017454447224736214f, 0.004470540210604668f, 0.0059363325126469135f, 0.013257250189781189f, 0.003642451949417591f, 0.022864151746034622f, 0.004475989378988743f, 0.003056711982935667f, 0.005541392136365175f, 0.01150681171566248f, 0.003735074307769537f, 0.01849072054028511f, 0.008201859891414642f, 0.01076987199485302f, 0.004797210451215506f, 0.004590913187712431f, 0.011219102889299393f, 0.02075774222612381f, 0.0032111885957419872f, 0.0162088293582201f, 0.012767381966114044f, 0.004663410596549511f, 0.007412823382765055f, 0.0049032666720449924f, 0.01947779580950737f, 0.0059433141723275185f, 0.004175546113401651f, 0.00881729181855917f, 0.008883649483323097f, 0.014464733190834522f, 0.00865310337394476f, 0.014692720957100391f, 0.009839060716331005f, 0.010901253670454025f, 0.026386456564068794f, 0.0037014945410192013f, 0.021424388512969017f, 0.004965388681739569f, 0.006529592908918858f, 0.02081284485757351f, 0.004749169573187828f, 0.008505751378834248f, 0.006622394546866417f, 0.010034909471869469f, 0.011656230315566063f, 0.007539152167737484f, 0.029582282528281212f, 0.01668510213494301f, 0.012680945917963982f, 0.026467667892575264f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #5 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_14_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.04061245173215866f),
    AI_PACK_INTQ_ZP(-11)))

/* Int quant #6 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_14_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 15,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0063539957627654076f, 0.015754587948322296f, 0.008179998956620693f, 0.008707074448466301f, 0.008376396261155605f, 0.010249714367091656f, 0.009500308893620968f, 0.008912635035812855f, 0.009260883554816246f, 0.008516751229763031f, 0.00861326977610588f, 0.010661381296813488f, 0.009282809682190418f, 0.011053669266402721f, 0.013207890093326569f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #7 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_15_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.04673511162400246f),
    AI_PACK_INTQ_ZP(-28)))

/* Int quant #8 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_15_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 90,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0017351630376651883f, 0.002073268173262477f, 0.0026951876934617758f, 0.0030642955098301172f, 0.0027376185171306133f, 0.0034203696995973587f, 0.003689129138365388f, 0.002695630304515362f, 0.0031124227680265903f, 0.0024678942281752825f, 0.003280113684013486f, 0.0025063154753297567f, 0.002016647020354867f, 0.0016398141160607338f, 0.00288231554441154f, 0.0010854050051420927f, 0.0012614285806193948f, 0.0035031980369240046f, 0.0015319084050133824f, 0.0030789882875978947f, 0.002243432682007551f, 0.005336585454642773f, 0.001710123848170042f, 0.0035613460931926966f, 0.0020464162807911634f, 0.002322104526683688f, 0.0029731993563473225f, 0.0024681412614881992f, 0.0036766654811799526f, 0.002461915137246251f, 0.002852829871699214f, 0.00255053979344666f, 0.002386791165918112f, 0.002959995064884424f, 0.0019211326725780964f, 0.002863197587430477f, 0.0033481630962342024f, 0.005178601946681738f, 0.0022785793989896774f, 0.0021612776909023523f, 0.0018843807047232985f, 0.003859722288325429f, 0.0031354371458292007f, 0.001598056871443987f, 0.002537938067689538f, 0.002920913277193904f, 0.003799466649070382f, 0.004615386016666889f, 0.0010080020874738693f, 0.005567772779613733f, 0.003634359920397401f, 0.003387853968888521f, 0.0032019999343901873f, 0.0035553143825381994f, 0.0036018379032611847f, 0.0017828099662438035f, 0.00525512034073472f, 0.0015373950591310859f, 0.0022607084829360247f, 0.0015965596539899707f, 0.004797450266778469f, 0.0025901170447468758f, 0.003017488168552518f, 0.0015730994055047631f, 0.0014836848713457584f, 0.0038302673492580652f, 0.0027149622328579426f, 0.00283237942494452f, 0.005231041926890612f, 0.001822013291530311f, 0.00277339993044734f, 0.00272686081007123f, 0.00237833708524704f, 0.002487699268385768f, 0.001994822872802615f, 0.004284210968762636f, 0.002548240590840578f, 0.0013972950400784612f, 0.0024533034302294254f, 0.002357359044253826f, 0.0022064053919166327f, 0.0026982498820871115f, 0.0030437682289630175f, 0.0015587580855935812f, 0.003390958998352289f, 0.003923600539565086f, 0.0016224305145442486f, 0.0019036162411794066f, 0.0021823332644999027f, 0.002452131127938628f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #9 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_18_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.006231115199625492f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #10 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_18_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005663677584379911f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #11 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_18_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 90,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.026797998696565628f, 0.01626666635274887f, 0.010629210621118546f, 0.013320023193955421f, 0.007627592422068119f, 0.020083682611584663f, 0.012754423543810844f, 0.007672842592000961f, 0.01233021542429924f, 0.010944049805402756f, 0.020840751007199287f, 0.005739507731050253f, 0.01849927380681038f, 0.0071836900897324085f, 0.012780428864061832f, 0.005624480079859495f, 0.011778180487453938f, 0.00886832270771265f, 0.016038808971643448f, 0.01386908907443285f, 0.017211655154824257f, 0.008999471552670002f, 0.013809065334498882f, 0.021580198779702187f, 0.012991296127438545f, 0.010507814586162567f, 0.009872937574982643f, 0.012274825014173985f, 0.01291098352521658f, 0.007814966142177582f, 0.021496949717402458f, 0.008922623470425606f, 0.015147685073316097f, 0.0075737470760941505f, 0.015029910020530224f, 0.007098458241671324f, 0.007858493365347385f, 0.01313849538564682f, 0.010547848418354988f, 0.009363810531795025f, 0.01084532868117094f, 0.007741670124232769f, 0.01721200719475746f, 0.02149743027985096f, 0.01168781891465187f, 0.013515535742044449f, 0.010742182843387127f, 0.01904778555035591f, 0.01084165833890438f, 0.006679315119981766f, 0.011429999954998493f, 0.018944961950182915f, 0.01398293673992157f, 0.01357745286077261f, 0.01982082612812519f, 0.01731596514582634f, 0.014595549553632736f, 0.01027450431138277f, 0.008385966531932354f, 0.01022096537053585f, 0.008111929520964622f, 0.0083389263600111f, 0.009883222170174122f, 0.009448032826185226f, 0.0138190146535635f, 0.012066028080880642f, 0.013598361983895302f, 0.0070471568033099174f, 0.01722307689487934f, 0.013340603560209274f, 0.009871156886219978f, 0.017017124220728874f, 0.012890034355223179f, 0.009547404013574123f, 0.01345799956470728f, 0.016569869592785835f, 0.01046799123287201f, 0.012710393406450748f, 0.0076429592445492744f, 0.01865602843463421f, 0.004783516749739647f, 0.01987067051231861f, 0.011738673783838749f, 0.02172868885099888f, 0.017692074179649353f, 0.014912019483745098f, 0.015693869441747665f, 0.006186326965689659f, 0.005223155487328768f, 0.010220324620604515f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #12 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_19_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03177373856306076f),
    AI_PACK_INTQ_ZP(-21)))

/* Int quant #13 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_19_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 15,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004608440678566694f, 0.006823831703513861f, 0.014689545147120953f, 0.012295939028263092f, 0.012417430989444256f, 0.008923355489969254f, 0.014947161078453064f, 0.006335843820124865f, 0.01583639159798622f, 0.00578131340444088f, 0.005292326677590609f, 0.007390387821942568f, 0.010606387630105019f, 0.0068786912597715855f, 0.003379123518243432f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #14 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_1_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0169081911444664f),
    AI_PACK_INTQ_ZP(-101)))

/* Int quant #15 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_1_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 3,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0012378100072965026f, 0.0010902818758040667f, 0.0018554596463218331f),
    AI_PACK_INTQ_ZP(0, 0, 0)))

/* Int quant #16 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_21_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.06779944151639938f),
    AI_PACK_INTQ_ZP(-19)))

/* Int quant #17 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_21_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 90,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.003964369185268879f, 0.004494024906307459f, 0.0022484895307570696f, 0.005823597777634859f, 0.0030522204469889402f, 0.004132684785872698f, 0.005372502375394106f, 0.005732222925871611f, 0.005418951157480478f, 0.0008274108404293656f, 0.0019056695746257901f, 0.0007426989614032209f, 0.003172973869368434f, 0.001672618673183024f, 0.0008707048837095499f, 0.0047056591138243675f, 0.0037107705138623714f, 0.002939096884801984f, 0.0043633743189275265f, 0.004426464904099703f, 0.0025007203221321106f, 0.002782063325867057f, 0.004038223065435886f, 0.004004630725830793f, 0.00378457666374743f, 0.00471724895760417f, 0.0010133003816008568f, 0.0010700889397412539f, 0.003596922382712364f, 0.0024191720876842737f, 0.0014932967023923993f, 0.0035167729947715998f, 0.0056081428192555904f, 0.005126046948134899f, 0.0015905167674645782f, 0.0027107649948447943f, 0.0069063883274793625f, 0.0025447935331612825f, 0.00222756783477962f, 0.0029118116945028305f, 0.004656785633414984f, 0.002630737842991948f, 0.00302163977175951f, 0.0010795567650347948f, 0.0010191844776272774f, 0.003930638078600168f, 0.001570528605952859f, 0.0026606523897498846f, 0.0033484208397567272f, 0.0032628837507218122f, 0.0010301874717697501f, 0.0034272943157702684f, 0.0034026470966637135f, 0.0028880424797534943f, 0.0027391009498387575f, 0.0020345274824649096f, 0.00364784081466496f, 0.0018421253189444542f, 0.003118549706414342f, 0.003706859890371561f, 0.0029305198695510626f, 0.0031500114127993584f, 0.0055286153219640255f, 0.003269192297011614f, 0.004520745016634464f, 0.0023917541839182377f, 0.003081093542277813f, 0.0036761900410056114f, 0.002924566389992833f, 0.0020903884433209896f, 0.0025314358063042164f, 0.0018092598766088486f, 0.002496501663699746f, 0.0023388946428894997f, 0.0012519287411123514f, 0.005785988178104162f, 0.0027771962340921164f, 0.0009581274352967739f, 0.0012213640147820115f, 0.0014090286567807198f, 0.005055586341768503f, 0.004096414428204298f, 0.0028072355780750513f, 0.0021050593350082636f, 0.0024198812898248434f, 0.004422616213560104f, 0.00464608846232295f, 0.004925290122628212f, 0.0025013028644025326f, 0.0026743074413388968f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #18 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_24_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.008346088230609894f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #19 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_24_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007742008194327354f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #20 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_24_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 90,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0033705830574035645f, 0.005174805875867605f, 0.01152205653488636f, 0.0032113150227814913f, 0.00551318284124136f, 0.006023739464581013f, 0.0052697379142045975f, 0.0031973738223314285f, 0.003669999772682786f, 0.012072904035449028f, 0.007965869270265102f, 0.015220706351101398f, 0.006753632333129644f, 0.01173698902130127f, 0.014001208357512951f, 0.004213646519929171f, 0.0047681741416454315f, 0.010020892135798931f, 0.007935745641589165f, 0.005798387806862593f, 0.005626434460282326f, 0.003456325037404895f, 0.005053555127233267f, 0.005441127810627222f, 0.006071111187338829f, 0.004661642014980316f, 0.013222791254520416f, 0.014108404517173767f, 0.00495085958391428f, 0.005034099332988262f, 0.011309266090393066f, 0.005879706237465143f, 0.004744918551295996f, 0.00720371026545763f, 0.012805531732738018f, 0.005550682079046965f, 0.0026803133077919483f, 0.0038180171977728605f, 0.007634573150426149f, 0.007018282078206539f, 0.004162556491792202f, 0.005223287269473076f, 0.008417715318500996f, 0.016463974490761757f, 0.010505999438464642f, 0.005445484071969986f, 0.009342210367321968f, 0.00888015516102314f, 0.0038647321052849293f, 0.005215486045926809f, 0.009481487795710564f, 0.006602580193430185f, 0.0030230500269681215f, 0.005922708194702864f, 0.003722391789779067f, 0.0037142515648156404f, 0.004573472775518894f, 0.003179008373990655f, 0.0033290626015514135f, 0.005182101856917143f, 0.0074509913101792336f, 0.01037587784230709f, 0.005809769965708256f, 0.0044373078271746635f, 0.005620388314127922f, 0.0047218082472682f, 0.0036248124670237303f, 0.005307122599333525f, 0.004792727530002594f, 0.012037914246320724f, 0.00599556602537632f, 0.01326248049736023f, 0.012252471409738064f, 0.006530395708978176f, 0.011918474920094013f, 0.004157566465437412f, 0.007585080340504646f, 0.01369896624237299f, 0.00905964057892561f, 0.00830929260700941f, 0.0038291863165795803f, 0.0063718450255692005f, 0.0037546006496995687f, 0.004297708161175251f, 0.004226277116686106f, 0.007718134205788374f, 0.005842899903655052f, 0.0032675019465386868f, 0.007133025210350752f, 0.005519574042409658f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #21 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_25_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03231767565011978f),
    AI_PACK_INTQ_ZP(10)))

/* Int quant #22 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_25_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 21,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.008644158020615578f, 0.009543545544147491f, 0.009906260296702385f, 0.007190863136202097f, 0.009441417641937733f, 0.006014958024024963f, 0.00946175679564476f, 0.010966083034873009f, 0.00917882565408945f, 0.008353670127689838f, 0.012822668068110943f, 0.010986697860062122f, 0.010074454359710217f, 0.010351783595979214f, 0.009289111942052841f, 0.010109864175319672f, 0.009026936255395412f, 0.009154762141406536f, 0.012567374855279922f, 0.007535675074905157f, 0.009476388804614544f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #23 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_26_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.023255424574017525f),
    AI_PACK_INTQ_ZP(-22)))

/* Int quant #24 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_26_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 126,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0025955222081393003f, 0.0019131270237267017f, 0.0025366037152707577f, 0.0030882121063768864f, 0.0015573144191876054f, 0.0017603000160306692f, 0.0016719792038202286f, 0.00196493836119771f, 0.0023589320480823517f, 0.0011733550345525146f, 0.0018798549426719546f, 0.0017070153262466192f, 0.0008867745636962354f, 0.0021514829713851213f, 0.000975888513494283f, 0.0017787585966289043f, 0.0019148082938045263f, 0.0018478065030649304f, 0.0012053819373250008f, 0.001727519673295319f, 0.0011933569330722094f, 0.0012496898416429758f, 0.0013281474821269512f, 0.0008953898213803768f, 0.0010020571062341332f, 0.001636301982216537f, 0.0017150590429082513f, 0.002491163555532694f, 0.0017498086672276258f, 0.0007999705849215388f, 0.0013122466625645757f, 0.0018457449041306973f, 0.002711796434596181f, 0.0018034313106909394f, 0.002337386831641197f, 0.0019874798599630594f, 0.0010399057064205408f, 0.002045603236183524f, 0.002004195237532258f, 0.0010264916345477104f, 0.0009621179779060185f, 0.0007574046612717211f, 0.001991669647395611f, 0.0014332705177366734f, 0.0018622492207214236f, 0.002049566013738513f, 0.0020047237630933523f, 0.0012525308411568403f, 0.001364056020975113f, 0.0018380183028057218f, 0.0020374301820993423f, 0.0015157022280618548f, 0.0008423143881373107f, 0.0012386094313114882f, 0.0014114734949544072f, 0.0014920597895979881f, 0.0019495183369144797f, 0.001336448360234499f, 0.0022228301968425512f, 0.0014902534894645214f, 0.0015247478149831295f, 0.0029795742593705654f, 0.0012962294276803732f, 0.00268537737429142f, 0.00185437744949013f, 0.0011550594354048371f, 0.0017040203092619777f, 0.001555781695060432f, 0.0009951890679076314f, 0.0010264008305966854f, 0.0017745575169101357f, 0.001734736724756658f, 0.0018174182623624802f, 0.001047293539159f, 0.0012683363165706396f, 0.0018569875974208117f, 0.0010364886838942766f, 0.0012401260901242495f, 0.0006353959324769676f, 0.001461573876440525f, 0.0015265042893588543f, 0.0024640189949423075f, 0.000933926145080477f, 0.003218092257156968f, 0.0002552785153966397f, 0.00027930043870583177f, 0.0013360108714550734f, 0.0015539780724793673f, 0.00126066489610821f, 8.905139839043841e-05f, 0.0006626787362620234f, 0.0014664778718724847f, 0.001990001415833831f, 0.0018608210375532508f, 0.0008861123351380229f, 0.0011121013667434454f, 0.0011420127702876925f, 0.001580523792654276f, 0.0017931493930518627f, 0.001662098802626133f, 8.358871127711609e-05f, 0.0015178462490439415f, 0.0017082961276173592f, 0.0021935049444437027f, 0.002282725414261222f, 0.0007408928941003978f, 0.0002778384950943291f, 0.0017186320619657636f, 0.0012874215608462691f, 0.0018486877670511603f, 0.0011686997022479773f, 0.0018791070906445384f, 0.0015569798415526748f, 0.00090434291632846f, 0.001483648782595992f, 0.0018729206640273333f, 0.0013593734474852681f, 0.0010549158323556185f, 0.00171267194673419f, 0.002798887901008129f, 0.0012418333208188415f, 0.00023914099438115954f, 0.0021982244215905666f, 0.0016280447598546743f, 0.002422057092189789f, 0.0011839637299999595f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #25 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_29_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0032058486249297857f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #26 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_29_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0027105100452899933f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #27 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_29_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 126,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.013600359670817852f, 0.005766567308455706f, 0.009778360836207867f, 0.025078466162085533f, 0.009146232157945633f, 0.016874391585588455f, 0.00944594107568264f, 0.009090595878660679f, 0.008823316544294357f, 0.01709156483411789f, 0.0043769460171461105f, 0.017627794295549393f, 0.007451687473803759f, 0.00828894879668951f, 0.009473122656345367f, 0.008684269152581692f, 0.011295177973806858f, 0.008140824735164642f, 0.010585150681436062f, 0.011046348139643669f, 0.008965250104665756f, 0.01124977320432663f, 0.0071359965950250626f, 0.01925153285264969f, 0.012063327245414257f, 0.010370860807597637f, 0.011025147512555122f, 0.010197770781815052f, 0.012060881592333317f, 0.013973823748528957f, 0.008984153158962727f, 0.008011679165065289f, 0.01351987849920988f, 0.008760624565184116f, 0.008054814301431179f, 0.011035620234906673f, 0.006970598362386227f, 0.013467886485159397f, 0.009691989049315453f, 0.019788265228271484f, 0.01118170004338026f, 0.0023797976318746805f, 0.01281750574707985f, 0.014930221252143383f, 0.018753668293356895f, 0.009050507098436356f, 0.012346331030130386f, 0.026598447933793068f, 0.011469868943095207f, 0.010873948223888874f, 0.008481554687023163f, 0.006378078833222389f, 0.00297722895629704f, 0.015261289663612843f, 0.007853983901441097f, 0.010338108986616135f, 0.008857717737555504f, 0.010335016995668411f, 0.007861792109906673f, 0.020451975986361504f, 0.017499130219221115f, 0.024183787405490875f, 0.016477691009640694f, 0.01638203114271164f, 0.013229385018348694f, 0.00805552676320076f, 0.009730841033160686f, 0.008593623526394367f, 0.017668291926383972f, 0.011108644306659698f, 0.014404557645320892f, 0.008841914124786854f, 0.011097832582890987f, 0.014144975692033768f, 0.008789481595158577f, 0.012581943534314632f, 0.007508884184062481f, 0.004216733854264021f, 0.002720403950661421f, 0.013778209686279297f, 0.009103241376578808f, 0.0017934173811227083f, 0.0036942355800420046f, 0.01906382106244564f, 0.004833856597542763f, 0.006550149526447058f, 0.011166353709995747f, 0.007566287647932768f, 0.010380160063505173f, 7.748005009489134e-05f, 0.0035339873284101486f, 0.00794098898768425f, 0.009339331649243832f, 0.01738683134317398f, 0.021302862092852592f, 0.011414612643420696f, 0.014399670995771885f, 0.01200193352997303f, 0.010174189694225788f, 0.005547038279473782f, 0.00033956588595174253f, 0.011557742953300476f, 0.008965849876403809f, 0.01795784756541252f, 0.009885773062705994f, 0.027386752888560295f, 0.026643691584467888f, 0.007924950681626797f, 0.006094297394156456f, 0.02149893157184124f, 0.011690341867506504f, 0.007439773064106703f, 0.01110135018825531f, 0.002934306161478162f, 0.006815044209361076f, 0.012115626595914364f, 0.015093475580215454f, 0.007762119639664888f, 0.012046962045133114f, 0.010057147592306137f, 0.008507225662469864f, 0.00720900809392333f, 0.008537615649402142f, 0.012651766650378704f, 0.01086103543639183f, 0.011993372812867165f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #28 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_30_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.01672500930726528f),
    AI_PACK_INTQ_ZP(-38)))

/* Int quant #29 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_30_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 21,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007966720499098301f, 0.005972801707684994f, 0.00830163061618805f, 0.00735860550776124f, 0.011915890499949455f, 0.013501032255589962f, 0.005874551832675934f, 0.00901823490858078f, 0.006962190382182598f, 0.004893746692687273f, 0.01096934825181961f, 0.00518064433708787f, 0.005930501036345959f, 0.00985313206911087f, 0.004986854270100594f, 0.010907038114964962f, 0.008799998089671135f, 0.008849811740219593f, 0.005475553683936596f, 0.006014565471559763f, 0.005481255706399679f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #30 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_32_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.019915401935577393f),
    AI_PACK_INTQ_ZP(-36)))

/* Int quant #31 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_32_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 126,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0012227011611685157f, 0.0012813431676477194f, 0.0013259414117783308f, 0.001140029402449727f, 0.0011268795933574438f, 0.0010009879479184747f, 0.002031337469816208f, 0.0017918270314112306f, 0.0023980538826435804f, 0.0010161370737478137f, 0.0011859616497531533f, 0.0011413914617151022f, 0.0012633252190425992f, 0.0009475966216996312f, 0.0013203895650804043f, 0.0012647645780816674f, 0.001260860008187592f, 0.0013504037633538246f, 4.698221164289862e-05f, 0.0021786873694509268f, 0.0013027737149968743f, 0.0008883937844075263f, 0.0012590772239491343f, 0.0023289781529456377f, 0.0018414516234770417f, 0.0013690629275515676f, 0.0010782108874991536f, 0.0017219320870935917f, 0.0015755646163597703f, 0.0012652743607759476f, 0.0016599706141278148f, 0.0012562173651531339f, 0.001143408939242363f, 0.002149949548766017f, 0.0011391851585358381f, 0.001495502656325698f, 0.0013248674804344773f, 0.0013537259073927999f, 0.0013605871936306357f, 0.0015388320898637176f, 0.0016741218278184533f, 0.00034021184546872973f, 0.001976842526346445f, 0.001471289899200201f, 0.0009949413361027837f, 0.0009901872836053371f, 0.0013024050276726484f, 0.0011704294010996819f, 0.0014031014870852232f, 0.001545750186778605f, 0.0011613459791988134f, 0.0015727856662124395f, 0.0014455056516453624f, 0.0012442085426300764f, 0.0012696789344772696f, 0.0030011788476258516f, 0.0019090356072410941f, 0.001476229284889996f, 0.0015617660246789455f, 0.0011628612410277128f, 0.001821857294999063f, 0.0009649142157286406f, 0.0007189213065430522f, 0.0002505618322174996f, 0.0015962193720042706f, 0.0013267811154946685f, 0.0015751093160361052f, 0.0010363925248384476f, 0.0012606838718056679f, 0.0015940021257847548f, 8.11159989098087e-05f, 0.00018590271065477282f, 0.001268252613954246f, 0.0010737538104876876f, 0.002428405685350299f, 0.0016519814962521195f, 0.0014360520290210843f, 0.001542109646834433f, 0.0016505717067047954f, 0.001940441783517599f, 0.0013593205949291587f, 0.0010154565097764134f, 0.0012002314906567335f, 0.0007337734568864107f, 0.0016013788990676403f, 0.0007997568463906646f, 0.001535738934762776f, 0.0017447767313569784f, 0.0017875578487291932f, 0.0007463692454621196f, 0.0029302064795047045f, 0.001189473900012672f, 0.0019785375334322453f, 0.0015987082151696086f, 0.0017006320413202047f, 0.0001656820677453652f, 0.0011139028938487172f, 0.0016918531619012356f, 0.001872924854978919f, 0.0016831059474498034f, 0.00016618598601780832f, 0.0011961986310780048f, 0.0024089738726615906f, 0.002005764050409198f, 0.0010709932539612055f, 0.0016680731205269694f, 0.0013055651215836406f, 0.0017528131138533354f, 0.0018036647234112024f, 0.0018981293542310596f, 0.0015366171719506383f, 0.0011075489455834031f, 0.0019415401620790362f, 0.0013231906341388822f, 0.0020723233465105295f, 0.0005976877873763442f, 0.0009715103078633547f, 0.0016748385969549417f, 0.0019666021689772606f, 0.001366967335343361f, 0.0011146006872877479f, 0.0017895355122163892f, 0.00161531544290483f, 0.003172231139615178f, 0.0015927099157124758f, 0.0014031536411494017f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #32 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_35_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0038159142713993788f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #33 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_35_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0025392286479473114f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #34 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_35_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 126,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005139322951436043f, 0.006848237011581659f, 0.0056422618217766285f, 0.006629357114434242f, 0.014011404477059841f, 0.009399785660207272f, 0.010262710973620415f, 0.011108186095952988f, 0.0049477131105959415f, 0.005281226709485054f, 0.009263088926672935f, 0.011818844825029373f, 0.00946019683033228f, 0.008667255751788616f, 0.011750875972211361f, 0.012692990712821484f, 0.01113185752183199f, 0.01000173855572939f, 5.0468875997466967e-05f, 0.01162721961736679f, 0.006107042543590069f, 0.009507063776254654f, 0.007852403447031975f, 0.008229638449847698f, 0.010779911652207375f, 0.00945742055773735f, 0.0036699888296425343f, 0.007394309621304274f, 0.009635398164391518f, 0.009035605937242508f, 0.012582825496792793f, 0.0062927370890975f, 0.005478211212903261f, 0.008065292611718178f, 0.009764956310391426f, 0.008598017506301403f, 0.011471055448055267f, 0.001973898382857442f, 0.014520314522087574f, 0.010141175240278244f, 0.009388193488121033f, 0.007113063707947731f, 0.016131293028593063f, 0.007523742504417896f, 0.00979684665799141f, 0.010534649714827538f, 0.009685241617262363f, 0.007439359091222286f, 0.013006704859435558f, 0.007528325542807579f, 0.0074166664853692055f, 0.005876621231436729f, 0.007641145959496498f, 0.009612237103283405f, 0.00937025435268879f, 0.004551663529127836f, 0.01427906472235918f, 0.009022217243909836f, 0.008156067691743374f, 0.006625220645219088f, 0.00843690987676382f, 0.010906544514000416f, 0.018681174144148827f, 0.0004754418332595378f, 0.009114607237279415f, 0.007377606816589832f, 0.010210495442152023f, 0.008520346134901047f, 0.01031909417361021f, 0.010105164721608162f, 0.0005260795587673783f, 0.005065038334578276f, 0.00835303496569395f, 0.00753466272726655f, 0.009498954750597477f, 0.0089450404047966f, 0.007909052073955536f, 0.009408107958734035f, 0.012346860952675343f, 0.01067406591027975f, 0.011438804678618908f, 0.00384797272272408f, 0.007697292137891054f, 0.0024043635930866003f, 0.010282137431204319f, 0.0076036108657717705f, 0.008204475045204163f, 0.009408572688698769f, 0.011700490489602089f, 0.019408676773309708f, 0.007720909547060728f, 0.00837340671569109f, 0.010163333266973495f, 0.010353648103773594f, 0.012977557256817818f, 0.01486643124371767f, 0.007104721385985613f, 0.007347883190959692f, 0.01604439876973629f, 0.006998551078140736f, 0.0012603617506101727f, 0.007488013245165348f, 0.010227725841104984f, 0.007906931452453136f, 0.0031088702380657196f, 0.008261608891189098f, 0.010000478476285934f, 0.011252057738602161f, 0.01204711478203535f, 0.010066572576761246f, 0.007025283295661211f, 0.01867801882326603f, 0.012463790364563465f, 0.008763263933360577f, 0.012120410799980164f, 0.008563932962715626f, 0.0076004923321306705f, 0.012524180114269257f, 0.017504381015896797f, 0.005628388375043869f, 0.006396161857992411f, 0.009359532967209816f, 0.010467201471328735f, 0.015217329375445843f, 0.013179323635995388f, 0.015788210555911064f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #35 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_36_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.012737296521663666f),
    AI_PACK_INTQ_ZP(-7)))

/* Int quant #36 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_36_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 21,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00888124294579029f, 0.010713506489992142f, 0.010670430958271027f, 0.006622356828302145f, 0.00900342408567667f, 0.014874819666147232f, 0.00546246999874711f, 0.006247386336326599f, 0.0070978738367557526f, 0.007181229535490274f, 0.0039298334158957005f, 0.007303630467504263f, 0.0068703689612448215f, 0.0057660359889268875f, 0.007079034578055143f, 0.007931353524327278f, 0.011706213466823101f, 0.008464762941002846f, 0.007404128089547157f, 0.008751368150115013f, 0.005503918044269085f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #37 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_38_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.04896901920437813f),
    AI_PACK_INTQ_ZP(-14)))

/* Int quant #38 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_38_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 126,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0021106256172060966f, 0.0009994797874242067f, 0.0021556441206485033f, 0.0034373996313661337f, 0.002561998786404729f, 0.0012913403334096074f, 0.002147279679775238f, 0.003043967764824629f, 0.001280129188671708f, 0.0010071945143863559f, 0.004267784301191568f, 0.0009528856608085334f, 0.00197112699970603f, 0.0021094230469316244f, 0.002603708766400814f, 0.001974978018552065f, 0.0021741974633187056f, 0.002645541913807392f, 0.00143728859256953f, 0.0014536527451127768f, 0.0017624133033677936f, 0.0024930268991738558f, 0.0019418835872784257f, 0.0024059887509793043f, 0.0026259366422891617f, 0.0026012982707470655f, 0.0033740841317921877f, 0.00269879843108356f, 0.0009953085100278258f, 0.0025481663178652525f, 0.0012570933904498816f, 0.002363484352827072f, 0.001908292411826551f, 0.003500202903524041f, 0.0012313667684793472f, 0.0020618706475943327f, 0.0028851390816271305f, 0.003312048502266407f, 0.002549361903220415f, 0.003233640920370817f, 0.0016576042398810387f, 0.002764705801382661f, 0.0047179898247122765f, 0.0020143473520874977f, 0.0018637481844052672f, 0.0027762807440012693f, 0.0033118585124611855f, 0.0028321449644863605f, 0.004362371284514666f, 0.003200364764779806f, 0.0023627944756299257f, 0.002323551569133997f, 0.002440688433125615f, 0.0020993337966501713f, 0.001778475590981543f, 0.002499259077012539f, 0.0023502192925661802f, 0.0016194351483136415f, 0.0037414003163576126f, 0.0017461179522797465f, 0.0014758494216948748f, 0.0025524222292006016f, 0.002543405396863818f, 0.002060407306998968f, 0.004544653929769993f, 0.004476184956729412f, 0.0014500919496640563f, 0.0037428070791065693f, 0.003151377197355032f, 0.0018470167415216565f, 0.0011650900123640895f, 0.0025678558740764856f, 0.003045727964490652f, 0.0021548790391534567f, 0.0019883341155946255f, 0.0015663347439840436f, 0.002511586295440793f, 0.0018269962165504694f, 0.00026831039576791227f, 0.0015677677001804113f, 0.0021935361437499523f, 0.002366541652008891f, 0.002143579302355647f, 0.0013177503133192658f, 0.0026528488378971815f, 0.0017037959769368172f, 0.0032877223566174507f, 0.0023043651599437f, 0.002486147452145815f, 0.002253826940432191f, 0.0009908052161335945f, 0.0011911895126104355f, 0.0013233802746981382f, 0.00281142583116889f, 0.0018507498316466808f, 0.0025250220205634832f, 0.0037913047708570957f, 0.0032061473466455936f, 0.001717159291729331f, 0.0012465277686715126f, 0.002479841932654381f, 0.0012973836855962873f, 0.0025120635982602835f, 0.003267469583079219f, 0.0032801139168441296f, 0.0022287259344011545f, 0.002536146203055978f, 0.002048540161922574f, 0.0012883213348686695f, 0.0016196086071431637f, 0.0011405842378735542f, 0.002091075759381056f, 0.001956815831363201f, 0.0017638185527175665f, 0.0031331584323197603f, 0.001330800587311387f, 0.003049023449420929f, 0.003138550790026784f, 0.002743331016972661f, 0.003971078433096409f, 0.002535901265218854f, 0.004226679913699627f, 0.0020858733914792538f, 0.002760108793154359f, 0.00476644653826952f, 0.0030835128854960203f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #39 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_41_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007024731021374464f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #40 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_41_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005431418307125568f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #41 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_41_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 126,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.009720180183649063f, 0.012621695175766945f, 0.004905556328594685f, 0.00719933956861496f, 0.0056761484593153f, 0.008036532439291477f, 0.004703097511082888f, 0.0046026078052818775f, 0.013510642573237419f, 0.008934765122830868f, 0.004565025679767132f, 0.015357675030827522f, 0.010202317498624325f, 0.010148887522518635f, 0.0036913235671818256f, 0.00422534579411149f, 0.0050159599632024765f, 0.003429315285757184f, 0.005732460878789425f, 0.006238454487174749f, 0.005488633178174496f, 0.006078315898776054f, 0.0043587395921349525f, 0.006348626688122749f, 0.005462629720568657f, 0.004968811757862568f, 0.007596950978040695f, 0.0056495629251003265f, 0.010221697390079498f, 0.005083088763058186f, 0.012595990672707558f, 0.005760218482464552f, 0.00648996327072382f, 0.005798533093184233f, 0.006450374610722065f, 0.00827093981206417f, 0.004738661460578442f, 0.0051811193116009235f, 0.004926031455397606f, 0.0052781556732952595f, 0.010177148506045341f, 0.005989637691527605f, 0.002749478677287698f, 0.010009147226810455f, 0.007991768419742584f, 0.0037609818391501904f, 0.0043686432763934135f, 0.0040113250724971294f, 0.005251116119325161f, 0.003814194817095995f, 0.004893295466899872f, 0.0030804581474512815f, 0.003074440872296691f, 0.004024633206427097f, 0.0104176364839077f, 0.005902798846364021f, 0.005807966459542513f, 0.005881042219698429f, 0.005651633255183697f, 0.0055926949717104435f, 0.009881765581667423f, 0.004595673177391291f, 0.006319430191069841f, 0.004083871841430664f, 0.003564506769180298f, 0.003616072703152895f, 0.003956575877964497f, 0.005002513062208891f, 0.0049085840582847595f, 0.00397031893953681f, 0.008883488364517689f, 0.008476825430989265f, 0.004108848050236702f, 0.009142802096903324f, 0.007332461886107922f, 0.011037410236895084f, 0.006059326697140932f, 0.010936254635453224f, 0.022099370136857033f, 0.010811523534357548f, 0.004472461994737387f, 0.003419541520997882f, 0.007910210639238358f, 0.007655112538486719f, 0.00309367966838181f, 0.004175805486738682f, 0.003840539138764143f, 0.004372616298496723f, 0.009980733506381512f, 0.008583617396652699f, 0.011236489750444889f, 0.007062219083309174f, 0.009372852742671967f, 0.005386996082961559f, 0.007223720662295818f, 0.008134284056723118f, 0.0069624497555196285f, 0.003932333085685968f, 0.004910603631287813f, 0.0055820089764893055f, 0.00488115381449461f, 0.009095711633563042f, 0.0056610554456710815f, 0.005476916674524546f, 0.003514986950904131f, 0.00394036527723074f, 0.005455640144646168f, 0.007764850277453661f, 0.006616220809519291f, 0.00812956877052784f, 0.009310388006269932f, 0.0066908737644553185f, 0.003907798323780298f, 0.004726261831820011f, 0.004183759447187185f, 0.006699253339320421f, 0.008206204511225224f, 0.004579600412398577f, 0.004473882261663675f, 0.006219855509698391f, 0.009184404276311398f, 0.0041968440636992455f, 0.005766923073679209f, 0.004962325561791658f, 0.0036757176276296377f, 0.004039559978991747f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #42 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_42_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02718888409435749f),
    AI_PACK_INTQ_ZP(-2)))

/* Int quant #43 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_42_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 42,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00447244755923748f, 0.007689798716455698f, 0.007851033471524715f, 0.007568208500742912f, 0.007200377061963081f, 0.005450761877000332f, 0.005684422329068184f, 0.006287751253694296f, 0.007598931901156902f, 0.00684368098154664f, 0.008300919085741043f, 0.008931613527238369f, 0.006219848524779081f, 0.007844648323953152f, 0.009058048017323017f, 0.007808116264641285f, 0.00826730951666832f, 0.012607979588210583f, 0.007776480633765459f, 0.00718582421541214f, 0.008067053742706776f, 0.006895989645272493f, 0.007734994404017925f, 0.006165998987853527f, 0.006543136667460203f, 0.006880647502839565f, 0.006010106299072504f, 0.008527173660695553f, 0.009503692388534546f, 0.004832238424569368f, 0.005948453675955534f, 0.006761785596609116f, 0.005162793677300215f, 0.007788420654833317f, 0.008688081987202168f, 0.007643349003046751f, 0.008646572008728981f, 0.005727422423660755f, 0.007249074522405863f, 0.008000570349395275f, 0.007365502882748842f, 0.006142285652458668f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #44 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_43_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.01610519178211689f),
    AI_PACK_INTQ_ZP(3)))

/* Int quant #45 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_43_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 252,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0006059419829398394f, 0.00068260746775195f, 0.000990130822174251f, 0.0010298531269654632f, 0.0005867223953828216f, 0.0004241417918819934f, 0.00011179607827216387f, 0.0010505111422389746f, 0.0006787193706259131f, 0.0008242318290285766f, 0.0009335831273347139f, 0.0010470260167494416f, 0.0014292591949924827f, 0.0006926464266143739f, 0.0009290198795497417f, 0.001057948567904532f, 0.0006466871127486229f, 0.0007044908124953508f, 0.0015352708287537098f, 0.0008432872709818184f, 0.0011560373241081834f, 0.0010321346344426274f, 0.00017103303980547935f, 0.00017746974481269717f, 0.00033043313305824995f, 0.0013168364530429244f, 0.00036683346843346953f, 0.0007668765028938651f, 0.0008468363666906953f, 0.0009036458795890212f, 0.0007474981830455363f, 0.0009174669976346195f, 0.0012020845897495747f, 0.0014211266534402966f, 0.0009408408077433705f, 0.0010708954650908709f, 0.001015981426462531f, 0.0014158980920910835f, 0.0005101838614791632f, 0.0001535758055979386f, 0.000815626815892756f, 0.0010258940747007728f, 8.237247675424442e-05f, 0.0006125342915765941f, 0.0013620707904919982f, 0.000705328187905252f, 0.0012361949775367975f, 0.0006035925471223891f, 0.0014685553032904863f, 0.00040084810461848974f, 0.001426260219886899f, 0.0007017615134827793f, 0.0008000676170922816f, 0.0008687375229783356f, 0.0010476646712049842f, 0.0012280804803594947f, 0.0009954830165952444f, 0.0006434901733882725f, 0.001964125083759427f, 0.000990094500593841f, 0.0017024577828124166f, 0.0005894479108974338f, 0.00038728516665287316f, 0.0011618417920544744f, 0.0004443019279278815f, 0.0007579779485240579f, 0.0012907296186313033f, 0.0004935634206049144f, 0.0009204575326293707f, 0.0008133119554258883f, 0.000924851163290441f, 0.0008205385529436171f, 0.0010959794744849205f, 0.0009316587238572538f, 0.0006206779507920146f, 0.0009328360902145505f, 0.0004987942520529032f, 0.001102821552194655f, 0.0010684874141588807f, 0.000841891800519079f, 0.0014064512215554714f, 0.0008233509142883122f, 9.449713979847729e-05f, 0.0006568940007127821f, 0.0006338171078823507f, 0.0010310785146430135f, 0.0009674773318693042f, 0.0014144917950034142f, 0.0009207173134200275f, 0.0006388877518475056f, 0.0007087070844136178f, 0.0017242050962522626f, 0.001540472381748259f, 0.0011621976736932993f, 0.0009890635265037417f, 0.001063136849552393f, 0.0009214001474902034f, 0.0008223860641010106f, 0.0011116312816739082f, 0.00021287643176037818f, 0.0011299947509542108f, 0.0009537125006318092f, 0.0011340773198753595f, 0.0006210887222550809f, 0.0009427141048945487f, 0.0007113711908459663f, 0.0005798576166853309f, 0.0007887283572927117f, 0.0005914335488341749f, 0.0007522450177930295f, 7.91384736658074e-05f, 0.0008492395863868296f, 0.0011493678903207183f, 0.0007482861983589828f, 0.0010849953396245837f, 0.0014204359613358974f, 0.000584946945309639f, 0.001203792984597385f, 0.0010697349207475781f, 0.0008921048138290644f, 0.0002615838311612606f, 0.000821823428850621f, 0.0007045457023195922f, 5.325052188709378e-05f, 0.0007948554120957851f, 0.0011302272323518991f, 0.0002358900965191424f, 0.0006426366744562984f, 0.0015162107301875949f, 0.0010769418440759182f, 0.0010864551877602935f, 4.443788930075243e-05f, 0.00012715713819488883f, 0.0008059226092882454f, 0.0010175462812185287f, 0.0009912153473123908f, 0.000609277980402112f, 0.0016456798184663057f, 0.0011934579815715551f, 0.0008064314024522901f, 0.0012380692642182112f, 0.000701882760040462f, 0.0008849299047142267f, 0.0010683974251151085f, 0.0012447645422071218f, 0.0009508105576969683f, 0.000950275338254869f, 0.0006050384254194796f, 0.001100135617889464f, 0.0009288383880630136f, 0.000995673006400466f, 0.001103710732422769f, 0.00011341679783072323f, 0.000571851443964988f, 0.0008738404721952975f, 0.0011650435626506805f, 0.0008373421733267605f, 0.0011494210921227932f, 0.0007522134110331535f, 0.0007150839664973319f, 0.0012772034388035536f, 0.0012985828798264265f, 0.0015194250736385584f, 0.001161553431302309f, 0.0008183970348909497f, 0.0010629314929246902f, 0.0009990548714995384f, 0.0005802990635856986f, 0.0010083388769999146f, 0.0007652891217730939f, 0.0016584050608798862f, 0.00021983434271533042f, 0.000859488791320473f, 0.000846685201395303f, 0.0010912340367212892f, 0.0008003279217518866f, 0.0010928541887551546f, 0.00016122414672281593f, 0.0014382129302248359f, 0.0003382466093171388f, 0.0010064304806292057f, 0.0007983131217770278f, 0.0008196576964110136f, 0.0016176683129742742f, 0.00022694394283462316f, 0.00176694814581424f, 0.0007629274623468518f, 0.0010555547196418047f, 0.0008603631285950541f, 0.0008315726881846786f, 0.0011419213842600584f, 0.001115283346734941f, 0.00048014975618571043f, 0.0008812194573692977f, 0.0012784961145371199f, 0.0008871480240486562f, 0.0008233400876633823f, 0.0009861784055829048f, 0.00016448693349957466f, 0.0009309538872912526f, 0.0015334878116846085f, 0.0009079767041839659f, 0.00012259250797796994f, 0.0015315664932131767f, 0.0006986800581216812f, 0.0010280254064127803f, 0.0005663117044605315f, 0.0009153540595434606f, 0.0013284366577863693f, 0.00015210160927381366f, 0.0009743505506776273f, 0.0008435766794718802f, 0.0011281738989055157f, 0.00080852274550125f, 0.0007618070230819285f, 0.0010907253017649055f, 0.0006012217490933836f, 0.0011780878994613886f, 0.001066894386895001f, 0.0008495841175317764f, 0.0010105404071509838f, 0.0009452931699343026f, 0.0007176414947025478f, 0.0010183063568547368f, 0.001650506746955216f, 0.0008386413101106882f, 0.0003232296439819038f, 0.0011092231143265963f, 0.0015229257987812161f, 0.001361417700536549f, 0.0009448878117837012f, 0.0013258198741823435f, 0.0016765155596658587f, 0.001148675917647779f, 0.0003863935125991702f, 0.0009814528748393059f, 0.0008525549783371389f, 0.00079777353676036f, 0.0003009431529790163f, 0.0013045696541666985f, 0.0006022399757057428f, 0.0013656879309564829f, 0.0007379791932180524f, 0.0007333245011977851f, 0.0010251961648464203f, 0.001115313614718616f, 0.0007994237821549177f, 0.0006856145337224007f, 0.0008104500593617558f, 0.0005977388354949653f, 0.0008877565269358456f, 0.0006779645336791873f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #46 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_46_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0024644627701491117f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #47 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_46_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0015711281448602676f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #48 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_46_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 252,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.012434501200914383f, 0.009754223749041557f, 0.010580463334918022f, 0.005945878569036722f, 0.0033099111169576645f, 0.003226113971322775f, 0.002805692609399557f, 0.008826096542179585f, 0.01169532909989357f, 0.004500230774283409f, 0.008211253210902214f, 0.009028610773384571f, 0.009700506925582886f, 0.008247719146311283f, 0.008415819145739079f, 0.009955760091543198f, 0.009681143797934055f, 0.01647416315972805f, 0.009238018654286861f, 0.00918615236878395f, 0.009997067041695118f, 0.0070284707471728325f, 0.004830524791032076f, 0.007062998134642839f, 0.010200895369052887f, 0.0104310167953372f, 0.00266642146743834f, 0.0034256535582244396f, 0.004290752578526735f, 0.008933087810873985f, 0.003964213188737631f, 0.015456562861800194f, 0.007712203543633223f, 0.016694888472557068f, 0.009397480636835098f, 0.006131029687821865f, 0.007671053055673838f, 0.005671212915331125f, 0.0022686237934976816f, 0.0014807552797719836f, 0.010613114573061466f, 0.009781737811863422f, 0.003375488566234708f, 0.004951471462845802f, 0.0059874034486711025f, 0.00908990204334259f, 0.007764152716845274f, 0.0054923961870372295f, 0.012973519042134285f, 0.0036099462304264307f, 0.009696483612060547f, 0.0035291090607643127f, 0.005570514593273401f, 0.00811799243092537f, 0.006293711718171835f, 0.007848677225410938f, 0.006923164241015911f, 0.011721799150109291f, 0.006885983981192112f, 0.008203917182981968f, 0.008700238540768623f, 0.0038565611466765404f, 0.0019185978453606367f, 0.01007687859237194f, 0.005345297046005726f, 0.007033985573798418f, 0.009472616948187351f, 0.0029324505012482405f, 0.005343726370483637f, 0.005157267674803734f, 0.008920484222471714f, 0.0037175093311816454f, 0.007522819563746452f, 0.007785184308886528f, 0.01066821999847889f, 0.009958055801689625f, 0.004570858087390661f, 0.006171839777380228f, 0.0038199545815587044f, 0.007235729601234198f, 0.01468223612755537f, 0.004552606027573347f, 0.000819727370981127f, 0.007501705549657345f, 0.006192105822265148f, 0.00681696692481637f, 0.01108997780829668f, 0.00840772781521082f, 0.007634175941348076f, 0.006892985198646784f, 0.004127538297325373f, 0.008521737530827522f, 0.003845144296064973f, 0.010538971982896328f, 0.0070420680567622185f, 0.008053729310631752f, 0.003578438889235258f, 0.0061885821633040905f, 0.012143959291279316f, 0.00024409961770288646f, 0.012481064535677433f, 0.008900396525859833f, 0.009702443145215511f, 0.007472418248653412f, 0.006089506205171347f, 0.0031009099911898375f, 0.003977891989052296f, 0.00707177072763443f, 0.005038752220571041f, 0.006250524893403053f, 0.0012474998366087675f, 0.005236251279711723f, 0.010730807669460773f, 0.007369589526206255f, 0.00721294479444623f, 0.013316945172846317f, 0.009482648223638535f, 0.014245881699025631f, 0.006846746429800987f, 0.007633661851286888f, 0.007880580611526966f, 0.009138327091932297f, 0.015151706524193287f, 0.0009910177905112505f, 0.017656447365880013f, 0.005292047746479511f, 0.007374792359769344f, 0.004397958982735872f, 0.012453291565179825f, 0.011177528649568558f, 0.007459230720996857f, 0.00044391013216227293f, 0.0008572670049034059f, 0.00663705775514245f, 0.008088544011116028f, 0.00966111570596695f, 0.002539973706007004f, 0.020253967493772507f, 0.007611538749188185f, 0.005712416488677263f, 0.014609790407121181f, 0.0031839152798056602f, 0.008239833638072014f, 0.008356284350156784f, 0.010459361597895622f, 0.008337876759469509f, 0.0044313762336969376f, 0.0132010318338871f, 0.00757746584713459f, 0.005134665872901678f, 0.01168359536677599f, 0.0045643337070941925f, 0.007884519174695015f, 0.005146104376763105f, 0.010060482658445835f, 0.007825454697012901f, 0.005420316942036152f, 0.00834973156452179f, 0.00949518010020256f, 0.005528778303414583f, 0.0061756581999361515f, 0.007535464596003294f, 0.010898412205278873f, 0.009835836477577686f, 0.0142891900613904f, 0.010463408194482327f, 0.005226279608905315f, 0.004947133827954531f, 0.007916317321360111f, 0.014478773809969425f, 0.009395837783813477f, 0.0012251175940036774f, 0.010788113810122013f, 0.013666302897036076f, 0.012792498804628849f, 0.009210838004946709f, 0.00995679572224617f, 0.006164240650832653f, 0.008245059289038181f, 0.0016187159344553947f, 0.006950282491743565f, 0.006348039023578167f, 0.007587961852550507f, 0.008334940299391747f, 0.0007027502870187163f, 0.008190308697521687f, 0.006606682203710079f, 0.007884487509727478f, 0.0071451617404818535f, 0.004833740647882223f, 0.004912237636744976f, 0.012279219925403595f, 0.004198732785880566f, 0.006500856950879097f, 0.008074067533016205f, 0.005351338069885969f, 0.0035587407182902098f, 0.005954717751592398f, 0.00154821143951267f, 0.011135990731418133f, 0.009529227390885353f, 0.0049274456687271595f, 3.728591400431469e-05f, 0.0095067098736763f, 0.0027683640364557505f, 0.006652032025158405f, 0.011770429089665413f, 0.006047786679118872f, 0.011403079144656658f, 0.005152082536369562f, 0.006016456056386232f, 0.008786669000983238f, 0.007349747233092785f, 0.007130077574402094f, 0.008044152520596981f, 0.016613658517599106f, 0.006388367619365454f, 0.011636492796242237f, 0.00547404121607542f, 0.00529388478025794f, 0.013265958055853844f, 0.007191377226263285f, 0.008486819453537464f, 0.004455585964024067f, 0.004929290618747473f, 0.0049665444530546665f, 0.003981256391853094f, 0.006009033881127834f, 0.009310579858720303f, 0.009472240693867207f, 0.003466020803898573f, 0.009936951100826263f, 0.008563252165913582f, 0.008738758973777294f, 0.00842366460710764f, 0.004709191620349884f, 0.005287710577249527f, 0.008099827915430069f, 0.0023636305704712868f, 0.012473187409341335f, 0.003723014844581485f, 0.006578302942216396f, 0.0071244193241000175f, 0.004439685493707657f, 0.007547642104327679f, 0.009763630107045174f, 0.012289214879274368f, 0.008416583761572838f, 0.009161400608718395f, 0.00660952553153038f, 0.009596298448741436f, 0.006336251273751259f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #49 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_47_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.01160969864577055f),
    AI_PACK_INTQ_ZP(-12)))

/* Int quant #50 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_47_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 42,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.013585030101239681f, 0.00240536080673337f, 0.00909970048815012f, 0.011454259976744652f, 0.006421186029911041f, 0.007709170691668987f, 0.005802366882562637f, 0.0072021703235805035f, 0.004847393836826086f, 0.007511912379413843f, 0.004356635734438896f, 0.0064926124177873135f, 0.005936327390372753f, 0.0038669374771416187f, 0.009009746834635735f, 0.006083351094275713f, 0.0047195167280733585f, 0.004063158296048641f, 0.004682949744164944f, 0.0039082360453903675f, 0.0042917500250041485f, 0.005853872746229172f, 0.006442583631724119f, 0.005221322178840637f, 0.005316087976098061f, 0.005361705087125301f, 0.002398564014583826f, 0.0027947542257606983f, 0.005671656224876642f, 0.010151431895792484f, 0.007335188798606396f, 0.007104082033038139f, 0.01082342118024826f, 0.0065843211486935616f, 0.004108932800590992f, 0.003930302336812019f, 0.00869359727948904f, 0.0070457435213029385f, 0.0035195103846490383f, 0.007144839037209749f, 0.004234933760017157f, 0.00492420420050621f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #51 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_49_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.014186490327119827f),
    AI_PACK_INTQ_ZP(-3)))

/* Int quant #52 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_49_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 252,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0008362008375115693f, 0.0005615656264126301f, 0.00031687793671153486f, 0.0010945205576717854f, 0.00020363571820780635f, 0.001354759093374014f, 0.001180516555905342f, 0.0011724339565262198f, 0.0010060900822281837f, 0.00013459408364724368f, 0.0005639945738948882f, 0.0006674036267213523f, 0.0007835918804630637f, 0.0009629619889892638f, 0.0011012982577085495f, 3.603110235417262e-05f, 0.0007440823246724904f, 0.0010764928301796317f, 0.0007596330251544714f, 0.0011701347539201379f, 0.0010009133256971836f, 0.0007456911844201386f, 0.0009220442152582109f, 0.00025117534096352756f, 0.0009066412458196282f, 0.0008144757011905313f, 0.0007625948637723923f, 0.001027237856760621f, 0.0013802851317450404f, 0.00011393294698791578f, 0.0009028459899127483f, 0.0013519366038963199f, 0.0009727824362926185f, 0.0009744781418703496f, 0.0009074931149370968f, 0.0009388713515363634f, 0.0013692165957763791f, 0.0010549308499321342f, 0.0008459803648293018f, 0.0010879491455852985f, 0.0006628148839809f, 0.0009193638688884676f, 0.00010062122601084411f, 6.998433673288673e-05f, 0.0009458485874347389f, 0.0008620102307759225f, 0.0005963068688288331f, 0.0013392859837040305f, 9.942003089236096e-05f, 0.0012787037994712591f, 0.0009530999232083559f, 0.0019617408979684114f, 0.0006310193566605449f, 0.00018906468176282942f, 0.0013612719485536218f, 0.00078842748189345f, 0.0008467865409329534f, 0.0011897713411599398f, 0.0012961713364347816f, 0.0013693852815777063f, 0.0008658780716359615f, 0.0009674566681496799f, 0.0009215142345055938f, 0.001148379989899695f, 0.0006014935206621885f, 0.00014398522034753114f, 0.0010521155782043934f, 0.0001731854135869071f, 0.0007594666676595807f, 0.0005038530798628926f, 0.0006108130910433829f, 8.688095113029703e-05f, 0.0011325743980705738f, 0.0011723225470632315f, 0.0007158452644944191f, 0.0010087151313200593f, 0.00012513878755271435f, 0.00011873868788825348f, 0.0008208798826672137f, 8.122983854264021e-05f, 0.0008199607254937291f, 0.0009097051224671304f, 7.639405521331355e-05f, 0.0009197196923196316f, 0.0010830224491655827f, 4.210427141515538e-05f, 0.0007814933196641505f, 0.0010271115461364388f, 0.0009520095773041248f, 0.0004358489823061973f, 0.0010646181181073189f, 0.0010524847311899066f, 0.00045992093509994447f, 0.0009262475068680942f, 4.07212100981269e-05f, 0.000277209299383685f, 0.0008566445903852582f, 0.0010036432649940252f, 0.00010359346924815327f, 0.0002284483634866774f, 0.0009792495984584093f, 0.0015006085159257054f, 0.0011412899475544691f, 4.3772030039690435e-05f, 0.0009616570896469057f, 0.0008965126471593976f, 0.001284423633478582f, 0.001361208618618548f, 0.000982159050181508f, 0.0010971351293846965f, 0.0005713329883292317f, 0.0006674202159047127f, 0.001097851898521185f, 0.0009817610261961818f, 0.000877257261890918f, 0.001050122664310038f, 0.0013544404646381736f, 9.436270920559764e-05f, 0.0010708774207159877f, 0.0012854293454438448f, 0.0008552022627554834f, 0.0007626709411852062f, 0.001201924285851419f, 0.0006850058562122285f, 9.526712528895587e-05f, 0.000879119907040149f, 0.0007000137702561915f, 0.0009741519461385906f, 0.0009568626410327852f, 0.0009516346035525203f, 0.0013605497078970075f, 9.395546658197418e-05f, 0.0008640831219963729f, 0.0007333385874517262f, 0.0005734282312914729f, 0.0009972552070394158f, 0.0008595959516242146f, 0.0012105918722227216f, 0.0009071153472177684f, 0.0005455607897602022f, 0.0013649004977196455f, 0.0006361454725265503f, 0.0011384108802303672f, 0.0007992038736119866f, 0.00018097909924108535f, 0.0011324398219585419f, 0.00028097006725147367f, 0.0008023310219869018f, 0.0012228799751028419f, 6.208186823641881e-05f, 0.0009420698042958975f, 0.0002212260733358562f, 0.0007308375206775963f, 0.0014912444166839123f, 0.00021821311383973807f, 0.000865936919581145f, 0.0005168426432646811f, 0.0008086592424660921f, 0.0007551557500846684f, 0.00014766371168661863f, 0.0011619157157838345f, 0.0011416177731007338f, 0.0010165323037654161f, 0.0011547892354428768f, 0.00039539532735943794f, 0.0006523141055367887f, 0.0013225168222561479f, 0.0009478348074480891f, 0.001080577028915286f, 0.001086193835362792f, 0.0008922718116082251f, 0.0008576845284551382f, 0.0007851951522752643f, 0.0006666412809863687f, 6.472096720244735e-05f, 0.0013797550927847624f, 0.0003713169426191598f, 0.001522708684206009f, 0.001085872994735837f, 0.0006272605969570577f, 0.0007445893133990467f, 0.0008292407146655023f, 0.0010862218914553523f, 0.00097749219276011f, 0.001431081909686327f, 0.0007404866628348827f, 0.0006513747503049672f, 0.0008066793088801205f, 0.000948605069424957f, 0.0008460484095849097f, 0.0005017634248360991f, 0.0009267823188565671f, 0.0003175106248818338f, 0.0013515475438907743f, 0.0002084107109112665f, 0.000757028697989881f, 0.0012405767338350415f, 0.0012370672775432467f, 0.0005328980041667819f, 0.0011579017154872417f, 0.0010610987665131688f, 0.0007803454645909369f, 0.0010255654342472553f, 0.001691895187832415f, 0.000916127348318696f, 0.00012261308438610286f, 5.628680082736537e-05f, 0.00108547683339566f, 0.0011436732020229101f, 0.0011987489415332675f, 0.0008464312995783985f, 0.0014492986956611276f, 0.0010845452779904008f, 0.00090975989587605f, 8.357328624697402e-05f, 0.0007469779811799526f, 0.0007890372653491795f, 0.0012685558758676052f, 0.0010573075851425529f, 4.827442899113521e-05f, 0.001134076970629394f, 0.000986333703622222f, 0.0008963306900113821f, 0.0011522201821208f, 0.0010392125695943832f, 0.001393541693687439f, 0.0011793443700298667f, 0.000639118894468993f, 0.0005011942703276873f, 0.0009057424613274634f, 0.001080091344192624f, 0.0008738739998079836f, 0.0007990117883309722f, 0.0010592073667794466f, 0.0008861530222930014f, 0.0010297881672158837f, 0.0009585787774994969f, 0.0017039639642462134f, 0.0011033844202756882f, 8.272595732705668e-05f, 0.0006421627476811409f, 0.00031952347490005195f, 0.00016882395721040666f, 0.0012388539034873247f, 0.0008114088559523225f, 0.0007020651828497648f, 0.001249210094101727f, 0.0008097070967778563f, 0.0009751520701684058f, 0.000924894236959517f, 0.0009223399101756513f, 0.0007890050183050334f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #53 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_4_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.003996017388999462f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #54 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_4_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 21,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0014928161399438977f, 0.0005088477046228945f, 0.002399589866399765f, 0.0007839030586183071f, 0.0015798700042068958f, 0.001425242400728166f, 0.0012727478751912713f, 0.0035484465770423412f, 0.0033198692835867405f, 0.00276765925809741f, 0.0031105910893529654f, 0.0018068538047373295f, 0.0012627586256712675f, 0.0005811252631247044f, 0.0016677448293194175f, 0.002260443288832903f, 0.0013071600114926696f, 0.0009404976735822856f, 0.0021240112837404013f, 0.0002719264884945005f, 0.0018218748737126589f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #55 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_52_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0024112979881465435f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #56 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_52_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0014421229716390371f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #57 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_52_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 252,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005581817124038935f, 0.0025864786002784967f, 0.0007038300391286612f, 0.006511741783469915f, 0.0017334091244265437f, 0.009220089763402939f, 0.013056810945272446f, 0.008159494958817959f, 0.00809333473443985f, 0.0025850010570138693f, 0.013324662111699581f, 0.005957064684480429f, 0.005149739794433117f, 0.005981508642435074f, 0.0048015061765909195f, 0.0004899753839708865f, 0.006172405555844307f, 0.006997511722147465f, 0.0036720081698149443f, 0.00936379935592413f, 0.010393531061708927f, 0.00687195872887969f, 0.00669375155121088f, 0.0020162989385426044f, 0.005800783634185791f, 0.0037858157884329557f, 0.0033632474951446056f, 0.006646507419645786f, 0.0033276595640927553f, 0.001031960709951818f, 0.005655174143612385f, 0.01062565017491579f, 0.004463437013328075f, 0.005098884925246239f, 0.005262651015073061f, 0.0054714260622859f, 0.00967276468873024f, 0.0047030020505189896f, 0.005110407713800669f, 0.010662746615707874f, 0.008066956885159016f, 0.004562797490507364f, 0.0018123906338587403f, 0.0014115599915385246f, 0.0031831334345042706f, 0.0063945697620511055f, 0.002724109683185816f, 0.010728907771408558f, 0.003248551394790411f, 0.00818233285099268f, 0.00497211329638958f, 0.011909659951925278f, 0.002812944585457444f, 0.0012234303867444396f, 0.0033985672052949667f, 0.004328940995037556f, 0.005759695544838905f, 0.007204427383840084f, 0.008190044201910496f, 0.007040603552013636f, 0.006116021890193224f, 0.00747537799179554f, 0.008388424292206764f, 0.009322425350546837f, 0.0022521032951772213f, 0.00027906408649869263f, 0.004409718792885542f, 0.0012878350680693984f, 0.00553769851103425f, 0.0034476572182029486f, 0.009313230402767658f, 0.0023614063393324614f, 0.00590412737801671f, 0.010852459818124771f, 0.009840347804129124f, 0.0038644399028271437f, 0.0007029707194305956f, 0.00033361854730173945f, 0.005200226325541735f, 0.0008087098249234259f, 0.005256992299109697f, 0.007966884411871433f, 0.00017330482660327107f, 0.011765548028051853f, 0.005150538869202137f, 0.0006597998435609043f, 0.004662094637751579f, 0.004282339476048946f, 0.004806960932910442f, 0.001430642674677074f, 0.006978889927268028f, 0.003851854708045721f, 0.00190373370423913f, 0.004998722579330206f, 0.0008498055976815522f, 0.00657594995573163f, 0.010084422305226326f, 0.005933663342148066f, 0.0035151324700564146f, 0.005649275612086058f, 0.006365708541125059f, 0.00915835052728653f, 0.00923584122210741f, 0.0017446874408051372f, 0.005020205397158861f, 0.0038924752734601498f, 0.007020765915513039f, 0.004732017405331135f, 0.003868894185870886f, 0.01061544194817543f, 0.0031761981081217527f, 0.0024918722920119762f, 0.006547355093061924f, 0.006497296504676342f, 0.0047585852444171906f, 0.0065749697387218475f, 0.00581569317728281f, 0.00019342286395840347f, 0.0037655921187251806f, 0.008221463300287724f, 0.005902761127799749f, 0.005333201494067907f, 0.006229356396943331f, 0.004119358491152525f, 0.00444552768021822f, 0.0026548421010375023f, 0.0057371086440980434f, 0.008052099496126175f, 0.003320639254525304f, 0.011932476423680782f, 0.015292201191186905f, 0.0015429304912686348f, 0.005170362535864115f, 0.005659843795001507f, 0.007067593280225992f, 0.007834427058696747f, 0.007191385142505169f, 0.006421984173357487f, 0.0036588602233678102f, 0.003064818913117051f, 0.007482267916202545f, 0.0064386166632175446f, 0.0050209262408316135f, 0.003986520692706108f, 0.002885029185563326f, 0.005133007653057575f, 0.005803158041089773f, 0.007819539867341518f, 0.00783937331289053f, 0.0007164627895690501f, 0.005064169876277447f, 0.0009843723382800817f, 0.005205560941249132f, 0.005290315952152014f, 0.0018837200477719307f, 0.003720011794939637f, 0.002223034156486392f, 0.007260261569172144f, 0.0029058351647108793f, 0.003628012491390109f, 0.005821948871016502f, 0.005740996915847063f, 0.0035708220675587654f, 0.004873791243880987f, 0.0012849164195358753f, 0.003935406915843487f, 0.006139347329735756f, 0.00898829661309719f, 0.005253558978438377f, 0.005932377651333809f, 0.004888010211288929f, 0.004717667121440172f, 0.006451054941862822f, 0.005453997757285833f, 0.00022104375238996f, 0.014689605683088303f, 0.009620139375329018f, 0.009578956291079521f, 0.008051090873777866f, 0.004439973272383213f, 0.0029809160623699427f, 0.007156522013247013f, 0.008448109030723572f, 0.01373848132789135f, 0.007079530041664839f, 0.0076629468239843845f, 0.001633708830922842f, 0.003281107172369957f, 0.012904050759971142f, 0.007200342137366533f, 0.0020338897593319416f, 0.005294987466186285f, 0.0011391561711207032f, 0.009859872050583363f, 0.008965400978922844f, 0.0035280687734484673f, 0.008967572823166847f, 0.006889063399285078f, 0.0019756918773055077f, 0.00749734602868557f, 0.005917175207287073f, 0.006818487774580717f, 0.00449717789888382f, 0.008541576564311981f, 0.0036788503639400005f, 0.0017325408989563584f, 0.0006950116949155927f, 0.005357073619961739f, 0.006337252911180258f, 0.006854781415313482f, 0.006438161246478558f, 0.009233552031219006f, 0.005208989605307579f, 0.007363332435488701f, 0.0010362715693190694f, 0.004044089931994677f, 0.0034963618963956833f, 0.006401499267667532f, 0.003268245607614517f, 0.0009964643977582455f, 0.004134836606681347f, 0.00263132993131876f, 0.004780831281095743f, 0.006826437544077635f, 0.01072860136628151f, 0.005844275001436472f, 0.00664405757561326f, 0.0033838681410998106f, 0.004948749206960201f, 0.0037010100204497576f, 0.00409811781719327f, 0.004290357232093811f, 0.008298960514366627f, 0.007708724122494459f, 0.0052159554325044155f, 0.004084554500877857f, 0.0069566708989441395f, 0.008267956785857677f, 0.0051703969947993755f, 0.0029222185257822275f, 0.00479578971862793f, 0.0021647734101861715f, 0.003740092506632209f, 0.005274546332657337f, 0.006465967278927565f, 0.0018284511752426624f, 0.015423429198563099f, 0.00381485722027719f, 0.004332556389272213f, 0.008538791909813881f, 0.005493536591529846f, 0.00437345914542675f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #58 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_53_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0114009203389287f),
    AI_PACK_INTQ_ZP(-26)))

/* Int quant #59 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_53_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 42,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.013777634128928185f, 0.005841867532581091f, 0.0054157632403075695f, 0.011316578835248947f, 0.006103259976953268f, 0.006965977605432272f, 0.005283794365823269f, 0.008894912898540497f, 0.003711831057444215f, 0.004550972953438759f, 0.002595953643321991f, 0.010166016407310963f, 0.002294400241225958f, 0.0030518609564751387f, 0.00889778696000576f, 0.0039328280836343765f, 0.004625019151717424f, 0.005192485637962818f, 0.00791933573782444f, 0.004509484861046076f, 0.004840757232159376f, 0.005824239458888769f, 0.00864064134657383f, 0.007124863564968109f, 0.005336567759513855f, 0.0037511512637138367f, 0.0023972969502210617f, 0.0038690229412168264f, 0.008722498081624508f, 0.0036590255331248045f, 0.005366626661270857f, 0.005570393521338701f, 0.010550176724791527f, 0.005888362880796194f, 0.005913167726248503f, 0.004936467856168747f, 0.010742762126028538f, 0.005708389449864626f, 0.005385787226259708f, 0.003057782771065831f, 0.0036882918793708086f, 0.0082072289660573f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #60 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_55_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.017662709578871727f),
    AI_PACK_INTQ_ZP(16)))

/* Int quant #61 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_55_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 252,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0009777368977665901f, 0.0009234073804691434f, 0.0013099809875711799f, 0.001844943268224597f, 0.0008131499635055661f, 0.0005713324062526226f, 0.00014663077308796346f, 0.0006560202455148101f, 0.00045564654283225536f, 0.0015368838794529438f, 0.0011098901741206646f, 0.0008346639224328101f, 8.732972491998225e-05f, 0.00043422498856671154f, 0.0013092844747006893f, 0.00037664134288206697f, 0.0008716447628103197f, 0.00014057500811759382f, 0.00064450828358531f, 0.000551291333977133f, 0.0006685635889880359f, 0.0010215445654466748f, 0.001350510399788618f, 0.0009258496575057507f, 0.0006674997275695205f, 0.0010906335664913058f, 0.0010696507524698973f, 0.00020579367992468178f, 0.0004865905502811074f, 0.0014032406033948064f, 0.0005705158691853285f, 0.0015176208689808846f, 0.0013113969471305609f, 0.0017121998826041818f, 0.0011432531755417585f, 0.0009802649728953838f, 0.0012489808723330498f, 0.0017398828640580177f, 0.00048550174687989056f, 0.00024157052394002676f, 0.0009183390066027641f, 0.001490029040724039f, 0.00021519440633710474f, 0.0005612086970359087f, 0.0013454424915835261f, 0.000754274835344404f, 0.0012721952516585588f, 0.002027708338573575f, 0.0006206086836755276f, 0.0009571851696819067f, 0.0011848518624901772f, 0.0009205845999531448f, 0.0020693622063845396f, 0.0007716272375546396f, 0.0008503235294483602f, 0.001328604994341731f, 0.0016536982730031013f, 0.0009394731605425477f, 0.001213681767694652f, 6.529987877001986e-05f, 0.00048237774171866477f, 0.0010741049190983176f, 0.001343528158031404f, 0.0006315831560641527f, 0.0011893463088199496f, 0.0007604998536407948f, 0.0011182271409779787f, 0.0013992578024044633f, 0.0011672810651361942f, 0.0009365752921439707f, 0.0010381287429481745f, 0.0013809395022690296f, 0.0016291002975776792f, 0.000767897698096931f, 0.0010318749118596315f, 0.0008724255603738129f, 0.0009929033694788814f, 0.0011304484214633703f, 0.00035946822026744485f, 0.0011641195742413402f, 9.330148895969614e-05f, 0.001097289496101439f, 9.585180669091642e-05f, 0.0011730226688086987f, 0.000990884262137115f, 0.0012192137073725462f, 0.001887851976789534f, 0.0006600535125471652f, 0.0010093935998156667f, 0.0009701069793663919f, 0.001090496894903481f, 0.0017220091540366411f, 0.0006278031505644321f, 0.0012642149813473225f, 0.00010370848758611828f, 0.0009326396393589675f, 0.00024401441623922437f, 0.00027952977688983083f, 0.000757350935600698f, 0.0005088789621368051f, 0.00037808637716807425f, 0.0004010925185866654f, 0.0014221351593732834f, 0.000677686941344291f, 0.00033521431032568216f, 0.0010719395941123366f, 0.0010824259370565414f, 0.0010431497357785702f, 0.0005933024222031236f, 0.00102472142316401f, 0.0012487436179071665f, 0.0008863060502335429f, 0.0009774180362001061f, 0.0008806884288787842f, 0.0010936139151453972f, 0.0008908762247301638f, 0.0009224460227414966f, 0.0009584858198650181f, 0.0007642938289791346f, 6.829894846305251e-05f, 0.0003677087661344558f, 3.456963167991489e-05f, 0.0009075573761947453f, 0.0013964429963380098f, 0.000887018337380141f, 0.0014264009660109878f, 0.0007742804009467363f, 0.0005581693258136511f, 0.0011152299121022224f, 0.00077544100349769f, 0.0007341706077568233f, 0.0013875984586775303f, 0.0011343560181558132f, 0.0013295693788677454f, 0.0009022480808198452f, 0.001402059686370194f, 0.0012325490824878216f, 0.0023950000759214163f, 0.0009723934927023947f, 0.0006880573346279562f, 0.00098547269590199f, 0.0009502263856120408f, 0.001156837330199778f, 0.0016187032451853156f, 0.0010261350544169545f, 0.0008064940921030939f, 0.00016172602772712708f, 0.0018993192352354527f, 0.0012514785630628467f, 0.0015169908292591572f, 0.0010297312401235104f, 0.0010785333579406142f, 0.0007856969023123384f, 0.0011128042824566364f, 0.0010004584910348058f, 0.0013011652044951916f, 0.0014173651579767466f, 0.0008233162807300687f, 0.0016219133976846933f, 0.001134225050918758f, 0.0005555741372518241f, 0.0006837158580310643f, 0.001009986735880375f, 0.0010998769430443645f, 0.0016377425054088235f, 0.0007318390998989344f, 0.0009397243848070502f, 0.0008760227356106043f, 0.000907201727386564f, 0.000929374888073653f, 0.0011661592870950699f, 0.0009626508108340204f, 0.00105497136246413f, 0.0011365424143150449f, 0.0005600210279226303f, 0.0009082732140086591f, 0.0007523752865381539f, 0.000577691534999758f, 0.001057579880580306f, 9.130531543632969e-05f, 0.0013843363849446177f, 0.0006824109586887062f, 0.0012056493433192372f, 0.0007275095558725297f, 0.00023663220054004341f, 0.0006439401186071336f, 0.0005105013842694461f, 0.00012249207065906376f, 0.0008528702310286462f, 0.0011428362922742963f, 0.0011061793193221092f, 6.176617171149701e-05f, 0.00012157188757555559f, 0.0010098182829096913f, 0.001291289459913969f, 0.0009413064690306783f, 0.0011484225979074836f, 0.00011319074110360816f, 0.0013991364976391196f, 0.0011325087398290634f, 0.0012286854907870293f, 0.0016624098643660545f, 0.0009747841395437717f, 0.0011413217289373279f, 0.001047606929205358f, 0.0011787752155214548f, 0.0013506073737517f, 0.0010979907820001245f, 8.703229832462966e-05f, 0.0002767638652585447f, 0.0009214278543367982f, 0.0015498317079618573f, 0.001397800981067121f, 0.00126901944167912f, 0.00048628548393025994f, 0.001450717099942267f, 0.0012177941389381886f, 0.0001730578369461f, 6.152217247290537e-05f, 0.0008388501591980457f, 0.0004258638946339488f, 0.00035256127011962235f, 0.0010325054172426462f, 0.0007607299485243857f, 0.0008228514925576746f, 0.0015142705524340272f, 0.0018695552134886384f, 0.0008975742966867983f, 0.0013938704505562782f, 0.0001597983209649101f, 0.0009177168249152601f, 0.00023380687343887985f, 0.0011146197794005275f, 0.001060011680237949f, 0.0006642063963226974f, 0.0008301712805405259f, 0.0008967281319200993f, 0.0004367225046735257f, 0.0012562773190438747f, 3.70268062397372e-05f, 0.0017311889678239822f, 0.001223433413542807f, 0.0010020032059401274f, 0.001245620078407228f, 0.0005543071310967207f, 0.0007468622643500566f, 0.00013968389248475432f, 0.0011449020821601152f, 0.0005192648386582732f, 0.0008243606425821781f, 0.0006184097146615386f, 0.0016706299502402544f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #62 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_58_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0028884506318718195f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #63 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_58_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0015313306357711554f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #64 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_58_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 252,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.006424796301871538f, 0.003385070711374283f, 0.006860865280032158f, 0.01079409010708332f, 0.006420095916837454f, 0.003129315096884966f, 0.004538984969258308f, 0.003997656516730785f, 0.0048171887174248695f, 0.007719344925135374f, 0.00636072875931859f, 0.003966407850384712f, 0.001908392645418644f, 0.0013389650266617537f, 0.005023718811571598f, 0.010334605351090431f, 0.009517999365925789f, 0.0026326985098421574f, 0.0019251680932939053f, 0.004411045927554369f, 0.007368515711277723f, 0.00724295387044549f, 0.0038425384555011988f, 0.0038548114243894815f, 0.002947557484731078f, 0.006993754766881466f, 0.005644225515425205f, 0.004048176575452089f, 0.0017913044430315495f, 0.011702349409461021f, 0.001941012917086482f, 0.013259030878543854f, 0.010168295353651047f, 0.01646227017045021f, 0.006065173540264368f, 0.006333914119750261f, 0.005082194227725267f, 0.007260357495397329f, 0.004205964505672455f, 0.0018300231313332915f, 0.004055079538375139f, 0.0074704308062791824f, 0.007059205323457718f, 0.010493982583284378f, 0.005268465727567673f, 0.005388191901147366f, 0.0045390380546450615f, 0.011221795342862606f, 0.008136307820677757f, 0.0059096007607877254f, 0.009758093394339085f, 0.0042494009248912334f, 0.008507912047207355f, 0.008897394873201847f, 0.007795724086463451f, 0.007526112254709005f, 0.01564643532037735f, 0.005289257969707251f, 0.01117338240146637f, 0.0006613107398152351f, 0.003508803201839328f, 0.008660084567964077f, 0.01507140975445509f, 0.009015979245305061f, 0.014888443984091282f, 0.006004066672176123f, 0.004961126483976841f, 0.0076284087263047695f, 0.007352652493864298f, 0.006921290885657072f, 0.00398209085687995f, 0.008011393249034882f, 0.009866093285381794f, 0.004820592701435089f, 0.004887990653514862f, 0.0063782017678022385f, 0.010861831717193127f, 0.003294913796707988f, 0.002129825297743082f, 0.004656301811337471f, 0.0031709845643490553f, 0.010690628550946712f, 0.0009851931827142835f, 0.006841059774160385f, 0.004950546193867922f, 0.005742715205997229f, 0.008319477550685406f, 0.004776385612785816f, 0.006899393629282713f, 0.008087171241641045f, 0.005170445889234543f, 0.007386747281998396f, 0.003904374549165368f, 0.005024326965212822f, 0.0017296267906203866f, 0.005662662908434868f, 0.0014893916668370366f, 0.008791775442659855f, 0.004004713147878647f, 0.0017649329965934157f, 0.003672989783808589f, 0.002471987623721361f, 0.008856518194079399f, 0.002888726070523262f, 0.0057533313520252705f, 0.0055065941996872425f, 0.004275546874850988f, 0.006158063653856516f, 0.002355065429583192f, 0.007038707844913006f, 0.006660162936896086f, 0.0073476373217999935f, 0.0052580451592803f, 0.00530918687582016f, 0.004257609602063894f, 0.0058632963337004185f, 0.007002593949437141f, 0.0058472175151109695f, 0.0051389955915510654f, 7.079128863551887e-06f, 0.0006241707014851272f, 6.702061364194378e-05f, 0.006651787087321281f, 0.004257809370756149f, 0.0038871753495186567f, 0.007893746718764305f, 0.004389251582324505f, 0.0019685057923197746f, 0.006991493050009012f, 0.005802699830383062f, 0.005256841890513897f, 0.00611032173037529f, 0.01024986058473587f, 0.009535049088299274f, 0.006554369814693928f, 0.0035137857776135206f, 0.007379378657788038f, 0.0062272800132632256f, 0.006931989919394255f, 0.004252241458743811f, 0.016061265021562576f, 0.009172460064291954f, 0.006078164558857679f, 0.018613645806908607f, 0.006683253683149815f, 0.006354831159114838f, 0.004607255104929209f, 0.009512773714959621f, 0.007940737530589104f, 0.014108878560364246f, 0.007610506843775511f, 0.007750242482870817f, 0.0047105480916798115f, 0.005130822770297527f, 0.006821939256042242f, 0.009685583412647247f, 0.00905795767903328f, 0.006326102185994387f, 0.009486613795161247f, 0.010389254428446293f, 0.0013437423622235656f, 0.0028511383570730686f, 0.006549450568854809f, 0.0061191958375275135f, 0.004984131548553705f, 0.006006859242916107f, 0.008267111144959927f, 0.006187065038830042f, 0.0058481269516050816f, 0.0075658997520804405f, 0.003262199694290757f, 0.003914054483175278f, 0.010451470501720905f, 0.009536556899547577f, 0.0017553927609696984f, 0.005176156293600798f, 0.003227917244657874f, 0.008128616958856583f, 0.0033962323796004057f, 0.0009908339707180858f, 0.008404380641877651f, 0.002614564262330532f, 0.011409176513552666f, 0.006820479407906532f, 0.001810133340768516f, 0.0044712042436003685f, 0.002178907161578536f, 0.004940674174576998f, 0.0038227413315325975f, 0.005982199218124151f, 0.005468899384140968f, 0.0004960789810866117f, 0.0021421622950583696f, 0.006529634352773428f, 0.002955569652840495f, 0.007076486013829708f, 0.006086972542107105f, 0.000247930089244619f, 0.007817823439836502f, 0.007804880850017071f, 0.006362528074532747f, 0.007056321948766708f, 0.0040289657190442085f, 0.005338781513273716f, 0.009392152540385723f, 0.0046069263480603695f, 0.010796774178743362f, 0.006075122393667698f, 0.0015187753597274423f, 0.0009834700031206012f, 0.004613957367837429f, 0.00933061819523573f, 0.004750505089759827f, 0.005186495371162891f, 0.0011923594865947962f, 0.01094197016209364f, 0.007728140335530043f, 0.002007438801229f, 0.0017620273865759373f, 0.004093585070222616f, 0.001865160302259028f, 0.0022087113466113806f, 0.00690440833568573f, 0.00339826219715178f, 0.008384492248296738f, 0.009955999441444874f, 0.006282042246311903f, 0.005751081742346287f, 0.010958670638501644f, 0.0032894709147512913f, 0.004103857092559338f, 0.006490872707217932f, 0.006599872838705778f, 0.005605312529951334f, 0.004514156375080347f, 0.003258166369050741f, 0.007718115113675594f, 0.004022857174277306f, 0.00469608698040247f, 0.0008019973174668849f, 0.007250774186104536f, 0.013540631160140038f, 0.005227669142186642f, 0.010378236882388592f, 0.003856073832139373f, 0.005956610199064016f, 0.00463899876922369f, 0.006816664710640907f, 0.002113868948072195f, 0.0036642218474298716f, 0.003301951801404357f, 0.015403270721435547f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #65 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_59_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.01202058233320713f),
    AI_PACK_INTQ_ZP(-2)))

/* Int quant #66 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_59_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 42,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.015461641363799572f, 0.003416107501834631f, 0.008534452877938747f, 0.011780696921050549f, 0.002729558851569891f, 0.007767918054014444f, 0.004002857953310013f, 0.00832425057888031f, 0.004313878249377012f, 0.00833919644355774f, 0.004546687006950378f, 0.006918247323483229f, 0.0027762711979448795f, 0.0024533532559871674f, 0.0075548612512648106f, 0.0029682714957743883f, 0.004757394548505545f, 0.004167710430920124f, 0.0055379136465489864f, 0.005717111751437187f, 0.0054610720835626125f, 0.004521944094449282f, 0.008726644329726696f, 0.008208838291466236f, 0.005666323006153107f, 0.006236748769879341f, 0.0008569548954255879f, 0.00484228041023016f, 0.006467066705226898f, 0.003410136792808771f, 0.004502636380493641f, 0.007765208370983601f, 0.00955470185726881f, 0.002972590969875455f, 0.009391133673489094f, 0.004953471478074789f, 0.008676805533468723f, 0.005833208095282316f, 0.0061284215189516544f, 0.003862925572320819f, 0.003796692006289959f, 0.00658496655523777f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #67 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_5_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.038338445127010345f),
    AI_PACK_INTQ_ZP(-27)))

/* Int quant #68 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_5_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 21,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02349039353430271f, 0.011273626238107681f, 0.018908726051449776f, 0.025716010481119156f, 0.027153195813298225f, 0.014456599950790405f, 0.017743831500411034f, 0.007206621114164591f, 0.0081856120377779f, 0.016361456364393234f, 0.01884765736758709f, 0.023075899109244347f, 0.037949152290821075f, 0.0035325679928064346f, 0.02904079109430313f, 0.01802193932235241f, 0.007183616515249014f, 0.02459191158413887f, 0.035019952803850174f, 0.02989235520362854f, 0.014951394870877266f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #69 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_61_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03117460198700428f),
    AI_PACK_INTQ_ZP(-13)))

/* Int quant #70 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_61_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 252,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.001394508988596499f, 0.001418704865500331f, 0.0016316415276378393f, 0.0016275604721158743f, 0.0025049892719835043f, 0.0020355978049337864f, 0.002344295149669051f, 0.0013376979622989893f, 0.0011287056840956211f, 0.002027825452387333f, 0.0022662337869405746f, 0.003050799947232008f, 0.0015576824080199003f, 0.0022784555330872536f, 0.0014681093161925673f, 0.0017650510417297482f, 0.0017156051471829414f, 0.0020531942136585712f, 0.0017628076020628214f, 0.002001600805670023f, 0.001798345590941608f, 0.0024374008644372225f, 0.001247222418896854f, 0.001873575965873897f, 0.0018402087735012174f, 0.001656156382523477f, 0.001008405932225287f, 0.00293603609316051f, 0.0022917483001947403f, 0.0018171329284086823f, 0.0013396156718954444f, 7.826976070646197e-05f, 0.0019963979721069336f, 0.0017611931543797255f, 0.0024813858326524496f, 0.001826530322432518f, 0.00228951801545918f, 7.21121032256633e-05f, 0.0016019463073462248f, 0.001984486123546958f, 0.0021259768400341272f, 0.0008918545790947974f, 0.0018140326719731092f, 0.0022121293004602194f, 0.0011795461177825928f, 0.0016681717243045568f, 0.001667159260250628f, 0.0010410489048808813f, 0.0027684858068823814f, 0.0017133824294432998f, 0.002005699323490262f, 0.0013823574408888817f, 0.001692793215624988f, 0.0021891992073506117f, 0.0017110862536355853f, 0.00227170018479228f, 0.0028639810625463724f, 0.002903488464653492f, 0.0014797596959397197f, 0.0018269437132403255f, 0.0019903588108718395f, 0.0016845744103193283f, 0.0020068869926035404f, 0.0018501242157071829f, 0.001614065608009696f, 0.0013346441555768251f, 0.0023320976179093122f, 0.0021090153604745865f, 0.0017735980218276381f, 0.0021697499323636293f, 0.0024819958489388227f, 0.0013587281573563814f, 0.0014182731974869967f, 0.0014582257717847824f, 0.002042977139353752f, 0.0016526695108041167f, 0.0015596946468576789f, 0.0019445210928097367f, 0.0015700499061495066f, 0.0030305730178952217f, 0.0017236549174413085f, 0.0014451402239501476f, 0.001749179675243795f, 0.001593605149537325f, 0.0016018954338505864f, 0.0015273308381438255f, 0.0019553457386791706f, 0.001272052526473999f, 0.001819251338019967f, 0.0014538723044097424f, 0.0020897979848086834f, 0.0008410613518208265f, 0.002187377540394664f, 0.00015540290041826665f, 0.0027314338367432356f, 0.0014326100936159492f, 0.0014754432486370206f, 0.0018643230432644486f, 0.0012031233636662364f, 0.0014356018509715796f, 0.0019939036574214697f, 0.0024189793039113283f, 0.001378218294121325f, 0.0019204081036150455f, 0.0018641831120476127f, 0.0016993713798001409f, 0.0020609672646969557f, 0.0010854899883270264f, 0.002537507563829422f, 0.0009680580697022378f, 0.0016071293503046036f, 0.0015480492729693651f, 0.0016498247859999537f, 0.0014117863029241562f, 0.0013685909798368812f, 0.0019998534116894007f, 0.0023875772021710873f, 0.0012329366290941834f, 0.0013479562476277351f, 0.0018467373447492719f, 0.0018265629187226295f, 0.0018764635315164924f, 7.883420767029747e-05f, 0.0014425150584429502f, 0.0019942892249673605f, 0.0013501807115972042f, 0.0018373280763626099f, 0.002000045496970415f, 0.0012060455046594143f, 0.0011353935115039349f, 0.0016767075285315514f, 0.0016428264789283276f, 0.0011743856593966484f, 0.0014270965475589037f, 0.0020548158790916204f, 0.0016285640886053443f, 0.001441423431970179f, 0.001231053494848311f, 0.001819175318814814f, 0.0015731186140328646f, 0.002116250805556774f, 0.003072635969147086f, 0.00232934788800776f, 5.1466995500959456e-05f, 0.002096407813951373f, 0.0023651053197681904f, 0.0011573954252526164f, 0.0022250658366829157f, 0.0019695120863616467f, 0.0013547306880354881f, 0.001981993205845356f, 0.0018112678080797195f, 0.0030928216874599457f, 0.0017654886469244957f, 0.0022955050226300955f, 0.0014046658761799335f, 0.0025803260505199432f, 0.002418867312371731f, 0.0015328919980674982f, 0.0022902085911482573f, 0.0014538686955347657f, 0.001361096859909594f, 0.0016314927488565445f, 0.0019141269149258733f, 0.0020152644719928503f, 0.0028091901913285255f, 0.0019205310381948948f, 0.001521934405900538f, 0.001387858996167779f, 0.001840398763306439f, 0.0023557336535304785f, 0.0017590367933735251f, 0.0020187359768897295f, 0.001167088863439858f, 0.0015889765927568078f, 0.002780505921691656f, 0.0017100443365052342f, 0.001740081119351089f, 0.0018595632864162326f, 0.0015340863028541207f, 0.0007801994797773659f, 0.002168548759073019f, 0.0014666703063994646f, 0.0021313861943781376f, 0.001413519843481481f, 0.0014634308172389865f, 0.0018688064301386476f, 0.0016785169718787074f, 0.0014368259580805898f, 0.001712336321361363f, 0.0014573816442862153f, 0.0013024115469306707f, 0.0030770888552069664f, 0.0025400016456842422f, 0.0017690184758976102f, 0.0014094066573306918f, 0.0010365984635427594f, 0.0017047303263098001f, 0.0015891942894086242f, 0.002149763982743025f, 0.001649890560656786f, 0.002017516875639558f, 0.0008586342446506023f, 0.0021247940603643656f, 0.0010897022439166903f, 0.0014466186985373497f, 0.0017091213958337903f, 0.0013489098055288196f, 0.002084320178255439f, 0.002248379634693265f, 0.001328775892034173f, 0.0012738524237647653f, 0.001676573185250163f, 0.0013898881152272224f, 0.001720232074148953f, 0.0020546552259474993f, 0.002440069802105427f, 0.0016796095296740532f, 0.0019096536561846733f, 0.0020259807351976633f, 0.0014691685792058706f, 0.002126659732311964f, 0.0018395499791949987f, 0.001824782113544643f, 0.0030739931389689445f, 0.001397548010572791f, 0.001624816213734448f, 0.0011643226025626063f, 0.0023026166018098593f, 0.0017178034177049994f, 0.001675953739322722f, 0.001652091508731246f, 0.0020911600440740585f, 0.0011603777529671788f, 0.002649312373250723f, 0.0020523089915513992f, 0.0017103770514950156f, 0.001256035640835762f, 0.00124299805611372f, 0.0016746738692745566f, 0.002805772703140974f, 0.0017039274098351598f, 0.0014282469637691975f, 0.0025397781282663345f, 0.00285008130595088f, 0.001833007438108325f, 0.0012673543533310294f, 0.0015975495334714651f, 0.001345968572422862f, 0.001474076183512807f, 0.0018491280497983098f, 0.0020060709211975336f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #71 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_64_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005784150213003159f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #72 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_64_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.003416813211515546f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #73 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_64_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 252,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.018560664728283882f, 0.011801355518400669f, 0.017111845314502716f, 0.010656206868588924f, 0.013973959721624851f, 0.013651018030941486f, 0.013993739150464535f, 0.006647583097219467f, 0.018068324774503708f, 0.013666560873389244f, 0.015314954333007336f, 0.01042263675481081f, 0.012435924261808395f, 0.02131444588303566f, 0.014197458513081074f, 0.012907283380627632f, 0.011427415534853935f, 0.015170538797974586f, 0.01196242868900299f, 0.008780371397733688f, 0.01511442195624113f, 0.011641805991530418f, 0.012423860840499401f, 0.016698922961950302f, 0.02003449760377407f, 0.01619003340601921f, 0.009238624945282936f, 0.0105598671361804f, 0.01946350745856762f, 0.016319798305630684f, 0.008969142101705074f, 0.00027000432601198554f, 0.014668192714452744f, 0.009375694207847118f, 0.011633598245680332f, 0.015019035898149014f, 0.009949340485036373f, 3.362903225934133e-05f, 0.020638594403862953f, 0.010175436735153198f, 0.004800635855644941f, 0.004207929130643606f, 0.01345766894519329f, 0.01725773885846138f, 0.01508463453501463f, 0.013873460702598095f, 0.016621707007288933f, 0.0062847319059073925f, 0.010709558613598347f, 0.018165184184908867f, 0.016547583043575287f, 0.00961653795093298f, 0.012273178435862064f, 0.008722975850105286f, 0.012278323993086815f, 0.004073848016560078f, 0.00633858609944582f, 0.020091090351343155f, 0.014246542006731033f, 0.011196179315447807f, 0.01334900688380003f, 0.011015582829713821f, 0.015137565322220325f, 0.012813586741685867f, 0.010754172690212727f, 0.012324313633143902f, 0.012524334713816643f, 0.012272519059479237f, 0.01393804419785738f, 0.013031902723014355f, 0.00663238437846303f, 0.0157155878841877f, 0.01603342406451702f, 0.01747235655784607f, 0.010889646597206593f, 0.008621873334050179f, 0.013201114721596241f, 0.015067941509187222f, 0.0096384696662426f, 0.01238571759313345f, 0.011433291248977184f, 0.014977078884840012f, 0.01293767150491476f, 0.013505661860108376f, 0.011495736427605152f, 0.008671938441693783f, 0.020360492169857025f, 0.01644204370677471f, 0.008558129891753197f, 0.013919481076300144f, 0.018493976444005966f, 0.004791200160980225f, 0.01613789051771164f, 0.001023289398290217f, 0.013890611939132214f, 0.011407055892050266f, 0.017598452046513557f, 0.013428732752799988f, 0.017952926456928253f, 0.006136496085673571f, 0.011336480267345905f, 0.004421948455274105f, 0.019136525690555573f, 0.009379281662404537f, 0.013232452794909477f, 0.013886244036257267f, 0.012389563955366611f, 0.007779574953019619f, 0.012792040593922138f, 0.019244080409407616f, 0.011983383446931839f, 0.012974181212484837f, 0.013237337581813335f, 0.011446387507021427f, 0.011473065242171288f, 0.0061340234242379665f, 0.017301706597208977f, 0.012409546412527561f, 0.01259519811719656f, 0.018055029213428497f, 0.015253878198564053f, 0.019948406144976616f, 0.00020906217105221003f, 0.011533327400684357f, 0.015848133713006973f, 0.009755661711096764f, 0.012407214380800724f, 0.0038162381388247013f, 0.016586147248744965f, 0.016652869060635567f, 0.016551585868000984f, 0.019711874425411224f, 0.009645061567425728f, 0.020486822351813316f, 0.0065294187515974045f, 0.02330496534705162f, 0.015712803229689598f, 0.012467416003346443f, 0.02018280141055584f, 0.010375254787504673f, 0.02018400840461254f, 0.016496844589710236f, 0.013387746177613735f, 4.0688420995138586e-05f, 0.01321075763553381f, 0.006792684085667133f, 0.02038762718439102f, 0.0070113264955580235f, 0.01692328415811062f, 0.01160711795091629f, 0.012622429989278316f, 0.013588483445346355f, 0.008479627780616283f, 0.008955412544310093f, 0.009119035676121712f, 0.012462757527828217f, 0.007914678193628788f, 0.013118300586938858f, 0.01417146809399128f, 0.014289130456745625f, 0.01783675327897072f, 0.014947453513741493f, 0.004181894939392805f, 0.015584791079163551f, 0.01293890830129385f, 0.01736655831336975f, 0.011284401640295982f, 0.013243613764643669f, 0.0125525938346982f, 0.012797766365110874f, 0.00863620825111866f, 0.013172340579330921f, 0.0162758007645607f, 0.01631191186606884f, 0.01494463998824358f, 0.0064131952822208405f, 0.01990506425499916f, 0.011567605659365654f, 0.012184386141598225f, 0.01772312819957733f, 0.006273253820836544f, 0.009078909642994404f, 0.009413903579115868f, 0.01449786126613617f, 0.02410588599741459f, 0.013425365090370178f, 0.010151938535273075f, 0.011008551344275475f, 0.015201716683804989f, 0.014485416933894157f, 0.016268253326416016f, 0.01559953112155199f, 0.007853426970541477f, 0.018762702122330666f, 0.007577009964734316f, 0.007846206426620483f, 0.01660049334168434f, 0.014712167903780937f, 0.015570244751870632f, 0.006676121614873409f, 0.017229387536644936f, 0.014640278182923794f, 0.01805495098233223f, 0.009321462363004684f, 0.016583513468503952f, 0.009487525559961796f, 0.013227416202425957f, 0.015800222754478455f, 0.013898547738790512f, 0.015936626121401787f, 0.011404678225517273f, 0.013210336677730083f, 0.01616024412214756f, 0.015457292087376118f, 0.012932621873915195f, 0.011526214890182018f, 0.024486906826496124f, 0.017117202281951904f, 0.007690439000725746f, 0.01027054525911808f, 0.011200129054486752f, 0.0138781713321805f, 0.010232563130557537f, 0.014523768797516823f, 0.01460202969610691f, 0.01297353021800518f, 0.011742621660232544f, 0.00672449916601181f, 0.014059903100132942f, 0.012236110866069794f, 0.01913134753704071f, 0.01838134415447712f, 0.009374365210533142f, 0.022727536037564278f, 0.004633870907127857f, 0.009245696477591991f, 0.006927168928086758f, 0.013193433173000813f, 0.007301792036741972f, 0.020217392593622208f, 0.00751428073272109f, 0.006250495091080666f, 0.006039183121174574f, 0.013019549660384655f, 0.015989013016223907f, 0.019212273880839348f, 0.006163316313177347f, 0.016707660630345345f, 0.010952302254736423f, 0.009506548754870892f, 0.016468022018671036f, 0.014564582146704197f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #74 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_65_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02073095366358757f),
    AI_PACK_INTQ_ZP(14)))

/* Int quant #75 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_65_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 63,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.003997568041086197f, 0.004500883165746927f, 0.0046853432431817055f, 0.00374639593064785f, 0.005400141701102257f, 0.006543655414134264f, 0.004229038022458553f, 0.00426398403942585f, 0.005251429043710232f, 0.004541462287306786f, 0.0049822465516626835f, 0.0034328633919358253f, 0.00424163555726409f, 0.004086028318852186f, 0.004180402494966984f, 0.0035094423219561577f, 0.0029444515239447355f, 0.004772001877427101f, 0.00456490321084857f, 0.003818889381363988f, 0.005335432942956686f, 0.005023081786930561f, 0.004852334037423134f, 0.003986125811934471f, 0.004390110727399588f, 0.0049369605258107185f, 0.005528497043997049f, 0.004979597870260477f, 0.004890989512205124f, 0.006003859452903271f, 0.005802048835903406f, 0.0053606717847287655f, 0.005542558617889881f, 0.004473977722227573f, 0.005459911189973354f, 0.0034170816652476788f, 0.004278434906154871f, 0.006802207324653864f, 0.00463843671604991f, 0.004733186215162277f, 0.005759113002568483f, 0.004284345079213381f, 0.004285779315978289f, 0.005656139459460974f, 0.003938268404453993f, 0.0047323680482804775f, 0.005185549147427082f, 0.004865050781518221f, 0.004495182074606419f, 0.003537984797731042f, 0.005417543929070234f, 0.003854548092931509f, 0.005904765333980322f, 0.004025489557534456f, 0.005494396202266216f, 0.004744720179587603f, 0.004555149935185909f, 0.005578058306127787f, 0.003477287944406271f, 0.005214058794081211f, 0.005120842717587948f, 0.00440576346591115f, 0.005158001556992531f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #76 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_66_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.018688825890421867f),
    AI_PACK_INTQ_ZP(-2)))

/* Int quant #77 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_66_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 378,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.001534847542643547f, 0.0010243540164083242f, 6.426297477446496e-05f, 0.0014937547966837883f, 0.0010874689323827624f, 0.00037262795376591384f, 0.0009512675460428f, 0.0018746608402580023f, 0.001649226644076407f, 0.0012261681258678436f, 0.0008064451976679265f, 0.0012059230357408524f, 0.000866183137986809f, 0.0005999156273901463f, 0.0006776071968488395f, 0.0017435218906030059f, 0.0011413508327677846f, 0.0006092145922593772f, 0.000996805145405233f, 0.0001391456462442875f, 0.001035434426739812f, 0.0011752628488466144f, 0.001299439580179751f, 0.0009820025879889727f, 0.0013951925793662667f, 0.0010319090215489268f, 0.0014043108094483614f, 0.0006595082231797278f, 9.119014430325478e-05f, 0.00040036492282524705f, 0.0011361556826159358f, 0.00010266134631820023f, 0.0007807884830981493f, 6.768778257537633e-05f, 0.001110616372898221f, 0.00025141515652649105f, 0.0011867072898894548f, 0.0014956084778532386f, 0.0015307603171095252f, 0.0003406161558814347f, 0.0011409042635932565f, 0.0007093772292137146f, 0.00012957106810063124f, 0.0016517372569069266f, 0.0013700752751901746f, 0.002079996047541499f, 0.0014377624029293656f, 0.0011400658404454589f, 0.00013749611389357597f, 0.0007727455231361091f, 0.0009655189933255315f, 0.0013204894494265318f, 0.0012716191122308373f, 0.0011176145635545254f, 0.0008204879122786224f, 0.0013630754547193646f, 0.0012829824117943645f, 0.0007756762788631022f, 0.0008617310086265206f, 9.599316399544477e-05f, 0.0016009052051231265f, 0.0010197666706517339f, 0.001403446076437831f, 0.00125321582891047f, 0.0010793175315484405f, 0.0013302440056577325f, 0.0008170341025106609f, 0.0010517510818317533f, 0.0016674846410751343f, 0.001573086716234684f, 0.00026453754981048405f, 0.0014441339299082756f, 0.001331767183728516f, 0.0011951595079153776f, 0.0012090005911886692f, 0.0010189167223870754f, 0.00013856621808372438f, 0.0009376227390021086f, 0.001245260937139392f, 0.0006086615612730384f, 0.0009386091260239482f, 0.0013217038940638304f, 9.915363625623286e-05f, 0.0015681914519518614f, 0.00011809942225227132f, 0.0012481233570724726f, 0.0010049317497760057f, 0.000854749116115272f, 0.0009684193064458668f, 0.00121336302254349f, 0.0009337662486359477f, 0.0007495146710425615f, 0.0014479388482868671f, 0.0011475406354293227f, 0.0005761079373769462f, 0.0011158960405737162f, 0.0013744790339842439f, 0.0012526065111160278f, 0.0012084310874342918f, 0.0002816062478814274f, 0.000999649171717465f, 0.0008008177392184734f, 0.0012846059398725629f, 0.0010883684735745192f, 0.0010728702181950212f, 0.00146015384234488f, 0.0012951561948284507f, 0.0007597533403895795f, 0.0008623931789770722f, 0.0006530333193950355f, 0.00019077023898717016f, 0.001248696120455861f, 0.0012402614811435342f, 0.001242932048626244f, 0.0011509429896250367f, 0.0017900055972859263f, 0.0007443084032274783f, 0.0008977747638709843f, 0.0008585812756791711f, 0.0012606478994712234f, 0.0026187561452388763f, 0.000757992675062269f, 0.0003783913271035999f, 0.0015761679969727993f, 0.0013379078591242433f, 0.0003802876453846693f, 0.0018297842470929027f, 0.001482232939451933f, 0.001860412652604282f, 0.0008102142019197345f, 0.0009061724413186312f, 9.991319529945031e-05f, 0.0010848445817828178f, 0.00111524504609406f, 0.0009367805323563516f, 0.0019913222640752792f, 9.090909588849172e-05f, 0.0010426294757053256f, 5.8592217101249844e-05f, 0.0010787672363221645f, 0.0021254124585539103f, 0.001039415947161615f, 0.0006498817820101976f, 0.0010727784829214215f, 0.0008915596990846097f, 0.001139953383244574f, 0.0015314625343307853f, 0.0011377412592992187f, 0.0014954472426325083f, 0.0012546995421871543f, 0.0009891600348055363f, 0.0015780784888193011f, 0.0010170995956286788f, 0.0020306911319494247f, 0.0009285990963689983f, 0.0006491738022305071f, 0.0016456403536722064f, 8.020819950615987e-05f, 0.0015428231563419104f, 0.0008157791453413665f, 0.0008291616104543209f, 0.00115187035407871f, 0.001910400460474193f, 0.0009000966674648225f, 0.0010059656342491508f, 0.0009286862332373857f, 0.000982633326202631f, 0.0009931749664247036f, 0.0012152002891525626f, 0.0013113206950947642f, 0.001014420879073441f, 0.0012845525052398443f, 0.0010197187075391412f, 0.0015678881900385022f, 0.0017170277424156666f, 0.001043875003233552f, 0.0011465109419077635f, 0.0014551007188856602f, 0.0009569090907461941f, 3.441262379055843e-05f, 0.00019115555915050209f, 0.0010415530996397138f, 5.577118645305745e-05f, 6.557247979799286e-05f, 0.00010686412861105055f, 0.0008526215679012239f, 0.0016900666523724794f, 0.00016693121870048344f, 0.0010081474902108312f, 0.0015222044894471765f, 0.0012208616826683283f, 0.0007993641193024814f, 0.0009484929032623768f, 0.00097727554384619f, 0.0015574180288240314f, 0.0017527525778859854f, 0.001398155465722084f, 0.002098129829391837f, 0.0010880230693146586f, 0.001243415754288435f, 0.0010094312019646168f, 0.0012007253244519234f, 0.0012813194189220667f, 0.0013023559004068375f, 0.0012890798971056938f, 0.0011173253878951073f, 0.0012685792753472924f, 0.0016863192431628704f, 0.0011133654043078423f, 0.0005994529346935451f, 0.001320483279414475f, 0.001516310265287757f, 0.0012413159711286426f, 0.001255286973901093f, 0.00020389043493196368f, 0.001091595971956849f, 0.0016194990603253245f, 0.0012217337498441339f, 0.0007259519188664854f, 8.238603186327964e-05f, 0.000947453489061445f, 0.0011933875503018498f, 0.000982732162810862f, 0.0002874416531994939f, 0.0013619476230815053f, 0.0011529269395396113f, 0.0009869831847026944f, 0.0014067859156057239f, 0.0014411077136173844f, 0.0009468964417465031f, 0.0012338226661086082f, 0.0003183852240908891f, 0.00022240537509787828f, 0.0006812374922446907f, 0.0001546365674585104f, 0.0010331483790650964f, 0.0012771921465173364f, 0.0009967000223696232f, 0.00017633101379033178f, 0.0012792734196409583f, 6.95681810611859e-05f, 0.0013011072296649218f, 0.00021179202303756028f, 0.0011726908851414919f, 0.00111898232717067f, 0.0014519504038617015f, 0.000996404909528792f, 6.367140304064378e-05f, 0.0010103018721565604f, 0.0014659635489806533f, 0.0008486743317916989f, 0.001178598846308887f, 0.00019622831314336509f, 0.0006479750154539943f, 0.0014561692951247096f, 0.0014895953936502337f, 0.0003022829769179225f, 0.0006467299535870552f, 0.0010552894091233611f, 0.001245027408003807f, 0.0012206383980810642f, 0.0009731486206874251f, 0.0013402646873146296f, 0.0011181792942807078f, 0.0010627893498167396f, 0.0011166849872097373f, 0.0008643867913633585f, 0.0003168107650708407f, 0.0002239309105789289f, 0.0017976047238335013f, 0.0014056639047339559f, 0.001086911535821855f, 0.00014606777403969318f, 0.0013476335443556309f, 0.00112159235868603f, 0.00014972213830333203f, 0.0008313828730024397f, 0.00026732083642855287f, 0.0012952707475051284f, 0.00090696761617437f, 0.0010205527069047093f, 0.0017955864313989878f, 0.0019070839043706656f, 0.0009441045112907887f, 0.0010911942226812243f, 0.0014057523803785443f, 0.0007826670771464705f, 0.0010292475344613194f, 0.0012859104899689555f, 0.00013716408284381032f, 0.0008111406350508332f, 0.0014691855758428574f, 0.0007865044171921909f, 0.0007870919653214514f, 0.00150365533772856f, 0.00010652060154825449f, 0.0008654515258967876f, 0.0018953211838379502f, 0.0014609388308599591f, 0.0010858866153284907f, 0.0013581975363194942f, 0.0010613127378746867f, 0.0014101259876042604f, 0.0007549310103058815f, 0.001107112388126552f, 0.0014094479847699404f, 0.0013298438861966133f, 0.0008451432222500443f, 5.1892064220737666e-05f, 0.0009682718082331121f, 0.0008747956599108875f, 0.0010086058173328638f, 0.0011244381312280893f, 0.001271387212909758f, 6.978044984862208e-05f, 0.0002719713083934039f, 0.000892237585503608f, 0.0011232370743528008f, 0.0013701508287340403f, 0.0012232494773343205f, 0.0008058618986979127f, 0.0012137707090005279f, 0.0016670665936544538f, 0.001061926712282002f, 0.0011503540445119143f, 0.001323180622421205f, 0.0011492175981402397f, 0.0007188025047071278f, 8.62523666000925e-05f, 0.0011235559359192848f, 0.0001121795576182194f, 5.028371015214361e-05f, 0.001630825805477798f, 0.0016910042613744736f, 0.0013931143330410123f, 0.0012283575488254428f, 0.0008035046630539f, 0.0011097434908151627f, 0.00031483900966122746f, 0.0005161017179489136f, 0.00018253781308885664f, 0.0013002270134165883f, 0.00010159255180042237f, 0.0010171764297410846f, 0.0017896711360663176f, 0.001583043485879898f, 0.0007925076060928404f, 0.0012359777465462685f, 0.00034600289654918015f, 0.0015230330172926188f, 0.0014694591518491507f, 0.0011353271547704935f, 0.0008206653874367476f, 0.0014635029947385192f, 0.0014542225981131196f, 0.0009106811485253274f, 0.0007678274996578693f, 0.0010342634050175548f, 0.0014331926358863711f, 0.001496287528425455f, 0.0011375176254659891f, 0.001237318036146462f, 0.0013301651924848557f, 0.002013185992836952f, 0.0008548432379029691f, 0.000997232156805694f, 0.00012052899546688423f, 0.001110767712816596f, 0.00015573558630421758f, 0.001599485520273447f, 0.0010763001628220081f, 0.0013140448136255145f, 0.0007643393473699689f, 7.182375702541322e-05f, 0.0011541869025677443f, 0.0012537866132333875f, 0.0016442432533949614f, 0.0011748031247407198f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #78 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_69_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004846158903092146f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #79 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_69_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00189220008905977f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #80 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_69_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 378,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.010449633002281189f, 0.006924005225300789f, 0.0011807926930487156f, 0.00610300013795495f, 0.005212063435465097f, 0.012917430140078068f, 0.0067510162480175495f, 0.006552319973707199f, 0.009938576258718967f, 0.008831318467855453f, 0.00455003697425127f, 0.010987336747348309f, 0.00884117279201746f, 0.0038914403412491083f, 0.003859791671857238f, 0.010039227083325386f, 0.0063511342741549015f, 0.005231797695159912f, 0.006244768388569355f, 0.0030505352187901735f, 0.007125089876353741f, 0.01108446903526783f, 0.01436119619756937f, 0.008115557953715324f, 0.011219926178455353f, 0.005547979846596718f, 0.005625931080430746f, 0.01415290404111147f, 0.001638049609027803f, 0.004167500417679548f, 0.007714744657278061f, 0.00022647746664006263f, 0.012300550006330013f, 0.0004354660923127085f, 0.0067740678787231445f, 0.005329288076609373f, 0.008580376394093037f, 0.0036262983921915293f, 0.007414164021611214f, 0.006266243755817413f, 0.00435303058475256f, 0.015049396082758904f, 0.0015796542866155505f, 0.009851046837866306f, 0.015485662035644054f, 0.01230187900364399f, 0.011622033081948757f, 0.010343934409320354f, 0.002113108756020665f, 0.005319722928106785f, 0.004912008065730333f, 0.006364203058183193f, 0.004140517674386501f, 0.007453101221472025f, 0.005897862836718559f, 0.004679063800722361f, 0.00895753875374794f, 0.011642474681138992f, 0.010582078248262405f, 0.0008554232772439718f, 0.005909561179578304f, 0.008487026207149029f, 0.00730870058760047f, 0.015540809370577335f, 0.010342433117330074f, 0.009390141814947128f, 0.004857345018535852f, 0.006876201368868351f, 0.0042338441126048565f, 0.008996527642011642f, 0.008114423602819443f, 0.006592171266674995f, 0.0087366858497262f, 0.007117647677659988f, 0.006699475459754467f, 0.003534044837579131f, 0.0005705480580218136f, 0.008178886957466602f, 0.008652910590171814f, 0.0015938032884150743f, 0.004453383851796389f, 0.007300209254026413f, 0.011867390014231205f, 0.009690585546195507f, 0.0011802577646449208f, 0.00919242762029171f, 0.00891476683318615f, 0.007249024696648121f, 0.006448586005717516f, 0.010812665335834026f, 0.005799881182610989f, 0.005750518757849932f, 0.007625599857419729f, 0.007134619168937206f, 0.001959049142897129f, 0.004332420881837606f, 0.008149750530719757f, 0.008150732144713402f, 0.0045214989222586155f, 0.002889742609113455f, 0.00610547699034214f, 0.009233609773218632f, 0.007571172900497913f, 0.009592265821993351f, 0.006299345288425684f, 0.009105383418500423f, 0.009479164145886898f, 0.004796057473868132f, 0.004223366267979145f, 0.0035336962901055813f, 0.005729136057198048f, 0.010292441584169865f, 0.008013738319277763f, 0.003938993439078331f, 0.005211823619902134f, 0.005812382325530052f, 0.004862865898758173f, 0.005185117945075035f, 0.007781225722283125f, 0.00800810195505619f, 0.006835690699517727f, 0.010435414500534534f, 0.0044239601120352745f, 0.009882170706987381f, 0.004771295934915543f, 0.002174908993765712f, 0.007286136504262686f, 0.008057921193540096f, 0.01182140875607729f, 0.011985850520431995f, 0.003102512564510107f, 0.001282085431739688f, 0.004160731099545956f, 0.00762328552082181f, 0.008824614807963371f, 0.008156736381351948f, 0.0004070425929967314f, 0.008879019878804684f, 0.00039183589979074895f, 0.004886808339506388f, 0.005264407955110073f, 0.008198232389986515f, 0.01765969581902027f, 0.003599308431148529f, 0.005306457635015249f, 0.005771782714873552f, 0.013839907944202423f, 0.005035416688770056f, 0.0059717209078371525f, 0.010174074210226536f, 0.006766126956790686f, 0.007986518554389477f, 0.004894941113889217f, 0.009108726866543293f, 0.008187325671315193f, 0.004396588075906038f, 0.00638232845813036f, 0.0010755289113149047f, 0.004869310185313225f, 0.011093134991824627f, 0.003632794599980116f, 0.004008943680673838f, 0.01290289405733347f, 0.0051950570195913315f, 0.00851372629404068f, 0.004597707651555538f, 0.008649255149066448f, 0.009251309558749199f, 0.013042754493653774f, 0.00970581453293562f, 0.00913260318338871f, 0.006992978043854237f, 0.013890513218939304f, 0.012157336808741093f, 0.008184915408492088f, 0.012169989757239819f, 0.00889390055090189f, 0.007954390719532967f, 0.005403628572821617f, 0.0004741302691400051f, 0.0038133389316499233f, 0.008936585858464241f, 3.586358070606366e-05f, 0.0005001001991331577f, 0.002318608108907938f, 0.008496830239892006f, 0.014264602214097977f, 0.0039872718043625355f, 0.007347550708800554f, 0.009220163337886333f, 0.007185239344835281f, 0.008182431571185589f, 0.006494791712611914f, 0.009156273677945137f, 0.010865844786167145f, 0.007146602030843496f, 0.008477304130792618f, 0.007934886030852795f, 0.008006441406905651f, 0.009402154944837093f, 0.009149842895567417f, 0.013158684596419334f, 0.0053863124921917915f, 0.01679125800728798f, 0.005336907226592302f, 0.009582370519638062f, 0.0038243962917476892f, 0.007089716382324696f, 0.008861231617629528f, 0.004488502163439989f, 0.008286028169095516f, 0.014531423337757587f, 0.005219566635787487f, 0.005874473601579666f, 0.0034986864775419235f, 0.009794139303267002f, 0.008154775016009808f, 0.004523395095020533f, 0.015464428812265396f, 0.0015521986642852426f, 0.008188568986952305f, 0.01063250657171011f, 0.007599497679620981f, 0.009990927763283253f, 0.008436444215476513f, 0.007474813144654036f, 0.004388011060655117f, 0.01042142603546381f, 0.007772961165755987f, 0.006959377788007259f, 0.008027184754610062f, 0.0033164203632622957f, 0.009848528541624546f, 0.003852135967463255f, 0.003899920731782913f, 0.007993936538696289f, 0.006224590353667736f, 0.00779448077082634f, 0.0027369584422558546f, 0.006015100982040167f, 0.0013171810423955321f, 0.00911798793822527f, 0.006423366256058216f, 0.009500306099653244f, 0.0053883930668234825f, 0.009256436489522457f, 0.01157055702060461f, 0.0013641981640830636f, 0.0067239305935800076f, 0.01878390833735466f, 0.003959097433835268f, 0.01495018694549799f, 0.007715744897723198f, 0.0045554256066679955f, 0.01133919507265091f, 0.007039030082523823f, 0.008125776425004005f, 0.0068803331814706326f, 0.010165693238377571f, 0.005557236727327108f, 0.007143015973269939f, 0.00473891943693161f, 0.009848376736044884f, 0.011323188431560993f, 0.00713573070243001f, 0.009591402485966682f, 0.003253512317314744f, 0.01029546745121479f, 0.008823485113680363f, 0.019468996673822403f, 0.00628897687420249f, 0.008862122893333435f, 0.0024873765651136637f, 0.010278237983584404f, 0.006810832303017378f, 0.002080034464597702f, 0.0032635137904435396f, 0.008054839447140694f, 0.012595167383551598f, 0.006884376984089613f, 0.007595068775117397f, 0.008267509751021862f, 0.011892002075910568f, 0.006201613694429398f, 0.004588325507938862f, 0.007039146032184362f, 0.002374092349782586f, 0.006374164018779993f, 0.012807954102754593f, 0.0013109000865370035f, 0.00297674466855824f, 0.011224753223359585f, 0.008968828245997429f, 0.005789264105260372f, 0.008240298368036747f, 0.002831042045727372f, 0.006956849247217178f, 0.011588521301746368f, 0.012517609633505344f, 0.011141897179186344f, 0.009444148279726505f, 0.009954065084457397f, 0.0030224130023270845f, 0.007621851284056902f, 0.009772672317922115f, 0.008575957268476486f, 0.01065877266228199f, 0.008852442726492882f, 0.0007537102792412043f, 0.0053734430111944675f, 0.011168383993208408f, 0.005021432880312204f, 0.005113883409649134f, 0.008708876557648182f, 0.0006168194231577218f, 0.0028029847890138626f, 0.00782786589115858f, 0.006047538947314024f, 0.004020927473902702f, 0.005118373781442642f, 0.004766223020851612f, 0.009134381078183651f, 0.009481227025389671f, 0.00433532427996397f, 0.00548360263928771f, 0.009065111167728901f, 0.0078045972622931f, 0.0047296578995883465f, 0.0005133039085194468f, 0.010553361847996712f, 0.0008385184919461608f, 3.539628232829273e-05f, 0.01048225723206997f, 0.00728562893345952f, 0.009729129262268543f, 0.014371502213180065f, 0.004329124931246042f, 0.010342635214328766f, 0.0077693103812634945f, 0.004137835931032896f, 0.003618222428485751f, 0.0082415034994483f, 0.002761867828667164f, 0.015168367885053158f, 0.00997636653482914f, 0.012288615107536316f, 0.009624597616493702f, 0.01408003456890583f, 0.004424991551786661f, 0.011406811885535717f, 0.008192417211830616f, 0.011049658991396427f, 0.010540480725467205f, 0.0037834499962627888f, 0.007803881075233221f, 0.0057713305577635765f, 0.005221833940595388f, 0.004023822024464607f, 0.010037041269242764f, 0.008375663310289383f, 0.007291457615792751f, 0.015437125228345394f, 0.007843561470508575f, 0.00520213833078742f, 0.009001440368592739f, 0.006201243959367275f, 0.0027357356157153845f, 0.006654138211160898f, 0.0034752264618873596f, 0.00774309691041708f, 0.0036553412210196257f, 0.00748839508742094f, 0.007010491099208593f, 0.000948762521147728f, 0.012720017693936825f, 0.008752143010497093f, 0.01192533876746893f, 0.006629535462707281f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #81 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_70_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.014826050028204918f),
    AI_PACK_INTQ_ZP(-9)))

/* Int quant #82 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_70_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 63,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005636738147586584f, 0.00043428249773569405f, 0.0068561057560145855f, 0.007206267677247524f, 0.007598279044032097f, 0.004537021275609732f, 0.007333098445087671f, 0.003617744892835617f, 0.004983091726899147f, 0.003930460661649704f, 0.006734107621014118f, 0.0020562007557600737f, 0.017781980335712433f, 0.011880546808242798f, 0.0032525055576115847f, 0.003755421144887805f, 0.00884287804365158f, 0.0017687027575448155f, 0.008162654004991055f, 0.007636088412255049f, 0.0056791468523442745f, 0.005011638160794973f, 0.00521556893363595f, 0.0014238139847293496f, 0.006229959893971682f, 0.008068759925663471f, 0.008470707572996616f, 0.008093715645372868f, 0.007374015636742115f, 0.011886980384588242f, 0.004888645373284817f, 0.0063208965584635735f, 0.00815091747790575f, 0.0062864297069609165f, 0.010074466466903687f, 0.0013368043582886457f, 0.004456112161278725f, 0.005716278217732906f, 0.007002594415098429f, 0.007721875794231892f, 0.009082606993615627f, 0.004396661184728146f, 0.00824451819062233f, 0.007695121690630913f, 0.006552401464432478f, 0.009218341670930386f, 0.006397338584065437f, 0.011740691028535366f, 0.0019131549634039402f, 0.011057114228606224f, 0.002493902575224638f, 0.002556558232754469f, 0.0033999658189713955f, 0.006651615723967552f, 0.008591010235249996f, 0.009675301611423492f, 0.015944190323352814f, 0.007554853335022926f, 0.006688895635306835f, 0.004860522225499153f, 0.004841748159378767f, 0.01631474867463112f, 0.00801518838852644f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #83 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_72_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.016687411814928055f),
    AI_PACK_INTQ_ZP(1)))

/* Int quant #84 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_72_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 378,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(6.941056199138984e-05f, 8.81018495419994e-05f, 0.0012249533319845796f, 0.00109477574005723f, 0.0011963228462263942f, 0.0015295138582587242f, 0.0008441412937827408f, 0.0007669582846574485f, 0.00028002826729789376f, 0.0009731989703141153f, 0.0012517007999122143f, 0.00044379389146342874f, 0.0007780291489325464f, 0.0012241011718288064f, 0.000940544530749321f, 0.00012066681665601209f, 0.0009482086752541363f, 0.0013672196073457599f, 0.00030268088448792696f, 0.0011406951816752553f, 0.0012262146919965744f, 0.00012902595335617661f, 0.00019489468832034618f, 0.001093578990548849f, 0.0011550174094736576f, 9.777185914572328e-05f, 0.0009479204891249537f, 0.0011464070994406939f, 0.0009102898766286671f, 0.0010491639841347933f, 7.36735382815823e-05f, 0.001615249435417354f, 0.0007804328924976289f, 0.00046182575169950724f, 0.0014752204297110438f, 0.001336637302301824f, 0.00120578205678612f, 0.0007761563756503165f, 0.00018822863057721406f, 0.0013463471550494432f, 4.947534034727141e-05f, 0.0008747174288146198f, 0.001345803844742477f, 0.00103057362139225f, 0.0011055029463022947f, 0.0011580599239096045f, 9.776385559234768e-05f, 0.0008873820770531893f, 0.00010518330236664042f, 8.36246254038997e-05f, 0.0011145477183163166f, 0.00012727867579087615f, 0.0014994388911873102f, 0.0008587713236920536f, 0.0011016882490366697f, 0.00029564512078650296f, 8.062048436840996e-05f, 8.419620280619711e-05f, 0.001017924165353179f, 0.00010332252713851631f, 0.00031571215367875993f, 0.0019910945557057858f, 0.001310871564783156f, 0.0008689039386808872f, 0.0018011366482824087f, 0.0019370446680113673f, 0.0001262371806660667f, 0.0011466840514913201f, 0.0013931742869317532f, 0.00016018479072954506f, 0.0009055357659235597f, 0.0006295125349424779f, 0.0003636278270278126f, 0.0002951602509710938f, 0.0008049026364460588f, 0.0011244465131312609f, 0.0011162537848576903f, 0.0008066286100074649f, 0.0009951223619282246f, 0.0008164746686816216f, 0.001089958706870675f, 0.001111102057620883f, 0.00011134760279674083f, 8.120075654005632e-05f, 0.0004088602727279067f, 0.0007333793328143656f, 0.0010524009121581912f, 0.0012302097165957093f, 0.0011636889539659023f, 0.0016052324790507555f, 0.0009596605668775737f, 0.00015729956794530153f, 0.0012338112574070692f, 0.001453776378184557f, 0.0005607729544863105f, 8.712712588021532e-05f, 0.0011853462783619761f, 0.0013322064187377691f, 0.00017779538757167757f, 0.00014823791570961475f, 0.0009161077323369682f, 0.0013537766644731164f, 0.0012247278355062008f, 0.0013953434536233544f, 0.0009511368116363883f, 0.0006356845260597765f, 0.0010272436775267124f, 0.0011688715312629938f, 0.0013175343628972769f, 0.0009743631235323846f, 0.0016806036001071334f, 0.000896236568223685f, 0.0008413333562202752f, 0.0005266547086648643f, 0.0006429314380511642f, 0.001308112172409892f, 0.0014577298425137997f, 0.0013416687725111842f, 0.0009338397067040205f, 0.0016258051618933678f, 0.00016902494826354086f, 0.0010410324903205037f, 0.0009563204366713762f, 0.0011715184664353728f, 0.0010496302274987102f, 0.0015316394856199622f, 0.0012396118836477399f, 0.0017078496748581529f, 0.0012957924045622349f, 0.0008847728604450822f, 0.001232756651006639f, 0.001414703787304461f, 0.0008165542385540903f, 0.0008723624632693827f, 0.0012858323752880096f, 0.0010302952723577619f, 0.0012094652047380805f, 0.0005545307067222893f, 0.0009693214669823647f, 0.00019435392459854484f, 0.001486991997808218f, 0.0010300445137545466f, 0.0014733822317793965f, 0.0012079996522516012f, 0.0007633828208781779f, 0.0005416734493337572f, 0.0012671246659010649f, 0.0012763243867084384f, 0.0011804519454017282f, 0.0014536265516653657f, 0.0012859655544161797f, 7.693107181694359e-05f, 0.0014355822931975126f, 0.00047523784451186657f, 0.0008650802192278206f, 0.000537133717443794f, 0.0011968367034569383f, 0.0013044410152360797f, 9.445804607821628e-05f, 0.0010861980263143778f, 0.0011438415385782719f, 0.0014598338166251779f, 0.0013416404835879803f, 0.0010930586140602827f, 0.0010381708852946758f, 0.0006839659763500094f, 0.001231263973750174f, 0.0011774584418162704f, 0.0012559860479086637f, 0.0015477701090276241f, 0.00017235867562703788f, 0.0014740495244041085f, 0.00025837350403890014f, 0.0006848439224995673f, 0.0008788720588199794f, 8.691132825333625e-05f, 0.00022322848963085562f, 0.0011015014024451375f, 0.00016433575365226716f, 0.0011349356500431895f, 5.395031985244714e-05f, 0.0011486669536679983f, 0.001360715483315289f, 0.001203280407935381f, 0.001176202204078436f, 0.0011777529725804925f, 0.0015183575451374054f, 0.0016513479640707374f, 0.0008156251860782504f, 0.0010073796147480607f, 0.0007519365753978491f, 0.001271927496418357f, 0.001014934852719307f, 0.0018486336339265108f, 0.0011230171658098698f, 0.00046391849173232913f, 0.0008624231559224427f, 8.863972470862791e-05f, 0.00010499126074137166f, 0.0009547756053507328f, 0.0010358571307733655f, 0.0005948977777734399f, 0.0011086869053542614f, 0.0016340891597792506f, 0.0010101977968588471f, 7.41369221941568e-05f, 0.0004550872545223683f, 0.0010561529779806733f, 0.0015130506362766027f, 0.0001477216137573123f, 0.0013101983349770308f, 0.0008366923430003226f, 0.0011115107918158174f, 0.001607228652574122f, 0.0016776231350377202f, 0.001204986940138042f, 0.000749038124922663f, 0.0011020959354937077f, 0.0012803850695490837f, 0.0015961832832545042f, 0.0010800741147249937f, 0.0012879946734756231f, 0.0013114151079207659f, 0.001225374173372984f, 0.0009764094138517976f, 0.0008524562581442297f, 0.0007724901661276817f, 0.0008970221970230341f, 0.0018887935439124703f, 0.0007166083669289947f, 0.0013978279894217849f, 0.0010700233979150653f, 0.0009016171097755432f, 0.0010008481331169605f, 0.0012668094132095575f, 0.0011064548743888736f, 0.0013047729153186083f, 0.0015014226082712412f, 0.0018286940176039934f, 0.0015931256348267198f, 0.0009493794641457498f, 0.0011601648293435574f, 0.0009609627886675298f, 6.051009404473007e-05f, 5.762892760685645e-05f, 0.00027586077339947224f, 0.0013152369065210223f, 0.0011150740319862962f, 0.001017734408378601f, 0.0012116124853491783f, 0.0011070905020460486f, 0.0012292383471503854f, 0.0010834999848157167f, 0.001537548378109932f, 0.0012111481046304107f, 0.000930536596570164f, 0.00125579081941396f, 0.001185181550681591f, 0.0008405863773077726f, 0.0012940129963681102f, 0.0008314406732097268f, 0.0010017502354457974f, 0.0006895637488923967f, 0.001581343007273972f, 0.0007725295727141201f, 0.0009031973895616829f, 0.0010972223244607449f, 0.001058619120158255f, 0.0011110742343589664f, 0.00076761917443946f, 0.0005900722462683916f, 0.0006296831415966153f, 0.0008077860111370683f, 0.0010693834628909826f, 0.0014113547513261437f, 0.0010867459932342172f, 0.001228530309163034f, 0.0023353209253400564f, 0.0015834865625947714f, 0.001089602243155241f, 0.0010050417622551322f, 0.0016485489904880524f, 0.0011302789207547903f, 0.00014854987966828048f, 0.0011266019428148866f, 0.0012174835428595543f, 0.0006231910665519536f, 4.012573481304571e-05f, 0.0009644916281104088f, 0.0010478321928530931f, 0.001288775121793151f, 0.0005901937838643789f, 7.341305899899453e-05f, 0.0010267897741869092f, 0.0010081571526825428f, 0.0006255191401578486f, 0.0005060949479229748f, 0.0013683476718142629f, 0.0011084440629929304f, 0.0009112015832215548f, 5.251630500424653e-05f, 0.0015167584642767906f, 0.0001661487913224846f, 0.0012049346696585417f, 0.0004823907802347094f, 0.0008895465871319175f, 0.0009795041987672448f, 0.0012170951813459396f, 4.1273891838500276e-05f, 0.0017741285264492035f, 0.0015131592517718673f, 0.0012339164968580008f, 0.0008335816091857851f, 0.0010009316029027104f, 0.0012753774644806981f, 0.0010433678980916739f, 0.0014907718868926167f, 0.00038344485801644623f, 0.0002558687119744718f, 0.0009448613855056465f, 0.0010380522580817342f, 4.77011562907137e-05f, 0.00011403454118408263f, 0.001010249019600451f, 0.0009449714561924338f, 0.0010963627137243748f, 0.0007590622990392148f, 0.0009635782334953547f, 0.00026350340340286493f, 0.0012194380396977067f, 0.0010742002632468939f, 0.0009727050783112645f, 0.001012754742987454f, 0.001311572501435876f, 6.721323006786406e-05f, 0.001032853382639587f, 8.512366912327707e-05f, 0.0003892134700436145f, 0.0007571798632852733f, 0.0002389181754551828f, 0.0011504641734063625f, 0.001182831940241158f, 0.0001106813142541796f, 0.001211252762004733f, 0.0010676283854991198f, 0.0010415210854262114f, 0.0010460512712597847f, 0.001292856759391725f, 0.00035660029971040785f, 0.0008493713103234768f, 0.0003018534043803811f, 0.0009329153108410537f, 0.001517691183835268f, 0.001194849144667387f, 0.00010324805771233514f, 0.0012296753702685237f, 0.0001954426261363551f, 0.0010929165873676538f, 0.0001364351192023605f, 0.001136115868575871f, 0.0012307261349633336f, 5.7919132814276963e-05f, 7.081455987645313e-05f, 0.0014103713911026716f, 0.0013086514081805944f, 0.0009605475352145731f, 6.323991692624986e-05f, 0.0001590639294590801f, 0.000968357315286994f, 0.00013267967733554542f, 0.0010502806399017572f, 0.0008800291689112782f, 0.0008768434636294842f, 0.0012885117903351784f, 0.0009639749187044799f, 0.00012029096978949383f, 0.0013139373622834682f, 0.0014963762369006872f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #85 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_75_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0029469698201864958f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #86 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_75_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0016428567469120026f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #87 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_75_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 378,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(4.964086474501528e-05f, 0.0020645270124077797f, 0.007845457643270493f, 0.005767287220805883f, 0.00879471842199564f, 0.008233862929046154f, 0.007665266282856464f, 0.0060070776380598545f, 0.007887903600931168f, 0.0037987269461154938f, 0.006873935926705599f, 0.002433991292491555f, 0.007589403074234724f, 0.007385131437331438f, 0.004750302992761135f, 3.67852408089675e-05f, 0.009741128422319889f, 0.00979029480367899f, 0.009596483781933784f, 0.00478133000433445f, 0.015270108357071877f, 0.0005676812143065035f, 0.007304441183805466f, 0.005953681655228138f, 0.012302468530833721f, 0.0007720774156041443f, 0.006875567138195038f, 0.013959432952105999f, 0.006230841390788555f, 0.003596206894144416f, 0.0006808839971199632f, 0.010488363914191723f, 0.004750817082822323f, 0.0022865065839141607f, 0.00684227142482996f, 0.004701927769929171f, 0.010014192201197147f, 0.0051425304263830185f, 0.005115711595863104f, 0.004212626721709967f, 0.0013285396853461862f, 0.004130612127482891f, 0.0034209415316581726f, 0.00972963497042656f, 0.006264205556362867f, 0.004306494724005461f, 0.003262892598286271f, 0.004695000126957893f, 0.002671815687790513f, 0.0023975211661309004f, 0.007361720781773329f, 0.003767110873013735f, 0.0067818365059792995f, 0.006963788066059351f, 0.0099222706630826f, 0.001813288195990026f, 0.0016746261389926076f, 4.327821807237342e-05f, 0.0042678238824009895f, 0.005781915038824081f, 0.009288154542446136f, 0.011089709587395191f, 0.006404360290616751f, 0.004524850752204657f, 0.012397314421832561f, 0.018043458461761475f, 0.0008258624584414065f, 0.009262320585548878f, 0.006832764949649572f, 0.0031366534531116486f, 0.004102160222828388f, 0.002711260225623846f, 0.0023976743686944246f, 0.0043869162909686565f, 0.006639378145337105f, 0.007102177012711763f, 0.0020189096685498953f, 0.005069330334663391f, 0.0032981648109853268f, 0.003395568113774061f, 0.006972091272473335f, 0.008801771327853203f, 0.0028785772155970335f, 0.0011315078008919954f, 0.0035162614658474922f, 0.013392731547355652f, 0.005706392228603363f, 0.004997794982045889f, 0.007939284667372704f, 0.007374806795269251f, 0.0039819637313485146f, 0.0015576697187498212f, 0.0042934296652674675f, 0.013467814773321152f, 0.004368092864751816f, 0.0005985377356410027f, 0.006892790086567402f, 0.0058237300254404545f, 0.0015839036786928773f, 0.008225609548389912f, 0.005514032207429409f, 0.00582875357940793f, 0.015001646243035793f, 0.006197089795023203f, 0.005431592930108309f, 0.008964071050286293f, 0.002648418303579092f, 0.0070257713086903095f, 0.00672829570248723f, 0.006520252209156752f, 0.008268858306109905f, 0.004271517973393202f, 0.006856140214949846f, 0.0035979654639959335f, 0.009644942358136177f, 0.00825923215597868f, 0.009237478487193584f, 0.0070637729950249195f, 0.011468958109617233f, 0.008005645126104355f, 0.005489968229085207f, 0.010428853332996368f, 0.011746644973754883f, 0.008198254741728306f, 0.0053327432833611965f, 0.010177282616496086f, 0.008157934062182903f, 0.008318346925079823f, 0.011665944941341877f, 0.011247281916439533f, 0.00561482971534133f, 0.00940326415002346f, 0.005878286436200142f, 0.0058999559842050076f, 0.008341992273926735f, 0.01138907391577959f, 0.008194714784622192f, 0.0052481889724731445f, 0.00921272300183773f, 0.004664347041398287f, 0.006195488851517439f, 0.0060227736830711365f, 0.007552552502602339f, 0.005723936483263969f, 0.0060534062795341015f, 0.0043235537596046925f, 0.011638874188065529f, 0.010357838124036789f, 0.010323522612452507f, 0.005484187975525856f, 0.0050323172472417355f, 0.0019986811093986034f, 0.01189484167844057f, 0.0019392038229852915f, 0.004332132171839476f, 0.0011975985253229737f, 0.013970129191875458f, 0.0049482667818665504f, 0.0023343919310718775f, 0.00670603709295392f, 0.0070569515228271484f, 0.007805249188095331f, 0.008203232660889626f, 0.004456480033695698f, 0.012294314801692963f, 0.003202019724994898f, 0.006295638624578714f, 0.005506759509444237f, 0.009219727478921413f, 0.008095454424619675f, 0.012066311202943325f, 0.009668136015534401f, 0.0038595828227698803f, 0.006083407439291477f, 0.006529408972710371f, 0.0030134718399494886f, 0.006483159959316254f, 0.010692938230931759f, 0.0001324514305451885f, 0.007878144271671772f, 1.5860001440159976e-05f, 0.0053921910002827644f, 0.007527902256697416f, 0.010334942489862442f, 0.004661643877625465f, 0.005624393932521343f, 0.011280459351837635f, 0.005296545568853617f, 0.00493976753205061f, 0.006881232839077711f, 0.002131229266524315f, 0.009336741641163826f, 0.010835002176463604f, 0.009664308279752731f, 0.005404742434620857f, 0.0007517780759371817f, 0.008024640381336212f, 0.0009775524958968163f, 0.0029327785596251488f, 0.006603117100894451f, 0.004913276061415672f, 0.010817102156579494f, 0.009165015071630478f, 0.008235066197812557f, 0.0049048238433897495f, 0.00025866576470434666f, 0.003466441296041012f, 0.006567363627254963f, 0.009630000218749046f, 0.0031145750544965267f, 0.00595430051907897f, 0.006542308256030083f, 0.01034990232437849f, 0.009027800522744656f, 0.00816694088280201f, 0.012853365391492844f, 0.005504005588591099f, 0.006135055795311928f, 0.01044402178376913f, 0.004353210795670748f, 0.008138838224112988f, 0.004290218465030193f, 0.00252864439971745f, 0.008699114434421062f, 0.004745472222566605f, 0.003582973266020417f, 0.006452647969126701f, 0.0037083602510392666f, 0.005358560010790825f, 0.00603448087349534f, 0.012097196653485298f, 0.006583768408745527f, 0.00409048143774271f, 0.008537085726857185f, 0.008066581562161446f, 0.007658415473997593f, 0.004882421810179949f, 0.0055322833359241486f, 0.015335221774876118f, 0.006769675295799971f, 0.008214622735977173f, 0.00797563511878252f, 0.004203259479254484f, 0.0014058785745874047f, 0.0011978412512689829f, 0.010418446734547615f, 0.008480104617774487f, 0.003618143731728196f, 0.01007011253386736f, 0.005303692072629929f, 0.0055478340946137905f, 0.006161469966173172f, 0.00907061155885458f, 0.011043901555240154f, 0.01220767479389906f, 0.006766418926417828f, 0.0052411737851798534f, 0.004225109703838825f, 0.005199262872338295f, 0.004121784120798111f, 0.007252581883221865f, 0.01012434158474207f, 0.0055829682387411594f, 0.007756418082863092f, 0.01026725023984909f, 0.004813298583030701f, 0.007236126810312271f, 0.005307554267346859f, 0.01790451444685459f, 0.005003149621188641f, 0.003946871496737003f, 0.005473241209983826f, 0.00730360159650445f, 0.00908462144434452f, 0.005271654110401869f, 0.006081146653741598f, 0.010233229026198387f, 0.003676588647067547f, 0.0039534191600978374f, 0.00355419865809381f, 0.007501534186303616f, 0.006145278457552195f, 0.004106932785362005f, 0.001701365690678358f, 0.005700394976884127f, 0.007601868826895952f, 0.002206596313044429f, 0.0006279688095673919f, 0.0032882578670978546f, 0.008350693620741367f, 0.008799172006547451f, 0.0033669176045805216f, 0.00154790747910738f, 0.0065361568704247475f, 0.006640975829213858f, 0.010094002820551395f, 0.004679278004914522f, 0.010341412387788296f, 0.0033054365776479244f, 0.006770146545022726f, 0.0002483279095031321f, 0.011105701327323914f, 0.0044976104982197285f, 0.006895636208355427f, 0.0013843552442267537f, 0.004253947176039219f, 0.005450120195746422f, 0.01347804069519043f, 0.0008225757046602666f, 0.008256914094090462f, 0.008059232495725155f, 0.00479251891374588f, 0.008767961524426937f, 0.007004123646765947f, 0.009375241585075855f, 0.006408557295799255f, 0.00580060388892889f, 0.008856427855789661f, 0.006345716770738363f, 0.008159861899912357f, 0.006776448339223862f, 4.297924169804901e-05f, 0.004798719193786383f, 0.00908324308693409f, 0.007293082773685455f, 0.009153461083769798f, 0.0021167576778680086f, 0.006372795440256596f, 0.0038409559056162834f, 0.008039110340178013f, 0.004549290053546429f, 0.008985266089439392f, 0.0068607209250330925f, 0.014480480924248695f, 0.0010350727243348956f, 0.007910052314400673f, 0.002917627338320017f, 0.0010274339001625776f, 0.004949306137859821f, 0.002509571146219969f, 0.008377578109502792f, 0.004777589347213507f, 0.002615270670503378f, 0.009179235436022282f, 0.0033698705956339836f, 0.005508084315806627f, 0.006620271597057581f, 0.011172403581440449f, 0.002500494010746479f, 0.008542908355593681f, 0.006232724990695715f, 0.005354259163141251f, 0.009554139338433743f, 0.005684189032763243f, 0.0020963873248547316f, 0.0065595549531280994f, 0.0015516612911596894f, 0.003029077546671033f, 0.0010331703815609217f, 0.004424819722771645f, 0.012064790353178978f, 0.0007703829323872924f, 2.7882228096132167e-05f, 0.005990327801555395f, 0.007501264102756977f, 0.006477546412497759f, 0.0008056714432314038f, 0.004387015011161566f, 0.00630568340420723f, 0.004030511248856783f, 0.009067646227777004f, 0.0073986598290503025f, 0.011152928695082664f, 0.010619893670082092f, 0.00646351370960474f, 0.01512132491916418f, 0.009967011399567127f, 0.005177016369998455f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #88 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_76_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0137214669957757f),
    AI_PACK_INTQ_ZP(24)))

/* Int quant #89 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_76_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 63,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.006196754518896341f, 0.000994107685983181f, 0.008593185804784298f, 0.004721709061414003f, 0.008101560175418854f, 0.004468063358217478f, 0.006911573000252247f, 0.0023236298002302647f, 0.0063443537801504135f, 0.009653855115175247f, 0.0102570541203022f, 0.0008194149704650044f, 0.010065079666674137f, 0.007606340106576681f, 0.0018131843535229564f, 0.004382406827062368f, 0.011393035762012005f, 0.0030723963864147663f, 0.00888808537274599f, 0.006643129978328943f, 0.0033864241559058428f, 0.004310710355639458f, 0.006523543037474155f, 0.0033347548451274633f, 0.006041408982127905f, 0.007983703166246414f, 0.007903889752924442f, 0.007029234431684017f, 0.007535524200648069f, 0.009143800474703312f, 0.004893824458122253f, 0.009061994031071663f, 0.006101248320192099f, 0.00826821755617857f, 0.006402282975614071f, 0.0027644294314086437f, 0.004714531358331442f, 0.006057093385607004f, 0.007685709744691849f, 0.007422334514558315f, 0.0071446653455495834f, 0.0037487915251404047f, 0.005987029522657394f, 0.006841447204351425f, 0.007120347116142511f, 0.007112797815352678f, 0.0071482290513813496f, 0.007872501388192177f, 0.004263697657734156f, 0.007076479960232973f, 0.003665112890303135f, 0.002474892884492874f, 0.004080963786691427f, 0.005832409020513296f, 0.007402632385492325f, 0.005273835267871618f, 0.006760971620678902f, 0.006256169639527798f, 0.009255447424948215f, 0.0035524286795407534f, 0.006874507293105125f, 0.01011686958372593f, 0.010223515331745148f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #90 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_78_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03471770137548447f),
    AI_PACK_INTQ_ZP(-10)))

/* Int quant #91 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_78_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 378,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0013898063916713f, 0.0016960473731160164f, 0.0020888689905405045f, 0.0020248957443982363f, 0.0017117677489295602f, 0.00024997020955197513f, 0.0019216752843931317f, 0.002123612677678466f, 0.0033055965323001146f, 0.0017894529737532139f, 0.002344355219975114f, 0.0017510239267721772f, 0.002175325993448496f, 0.002205204451456666f, 0.0015730293234810233f, 0.001862592063844204f, 0.0018828968750312924f, 0.0016887823585420847f, 0.001610752078704536f, 0.0020210063084959984f, 0.001281060162000358f, 0.002756798639893532f, 0.002061452018097043f, 0.002879498992115259f, 0.0016580470837652683f, 0.002326179761439562f, 0.002210667822510004f, 0.0014841801021248102f, 0.0023321614135056734f, 0.0006281007081270218f, 0.0019260791596025229f, 0.002047779969871044f, 0.0019297999097034335f, 0.00023955166398081928f, 0.0019877576269209385f, 0.0018060755683109164f, 0.0019765545148402452f, 0.001762692118063569f, 0.001985231414437294f, 0.002416769042611122f, 0.002406895160675049f, 0.000988768762908876f, 0.0006266787531785667f, 0.0015597745077684522f, 0.0011361888609826565f, 0.0015863770386204123f, 0.0016637127846479416f, 0.0019064436201006174f, 0.001148331561125815f, 0.0017074760980904102f, 0.0026989784091711044f, 0.00011300299956928939f, 0.0022766466718167067f, 0.00185279396828264f, 0.002952841343358159f, 0.0020684078335762024f, 0.0018503392348065972f, 0.0014875244814902544f, 0.002709359861910343f, 0.0019578859210014343f, 0.0031271986663341522f, 0.002180598909035325f, 0.0003506514767650515f, 0.001954012317582965f, 0.002211057348176837f, 0.002362386556342244f, 0.0030226092785596848f, 0.003929481841623783f, 0.0012441802537068725f, 0.001591978594660759f, 0.0021872345823794603f, 0.002028245246037841f, 0.003704443806782365f, 0.0024001228157430887f, 0.0024157410953193903f, 0.0023372764699161053f, 0.00208843732252717f, 0.002745456760749221f, 0.001729161012917757f, 0.0018470005597919226f, 0.002704121870920062f, 0.001633695443160832f, 0.002489168429747224f, 0.0011027290020138025f, 0.0003947133373003453f, 0.002611265517771244f, 0.0016521268989890814f, 0.0016310171922668815f, 0.0015602930216118693f, 0.001927399542182684f, 0.0010877365712076426f, 0.002313063945621252f, 0.0013986293924972415f, 0.0026364768855273724f, 0.0018440925050526857f, 0.001928210025653243f, 0.0019054679432883859f, 0.002171824686229229f, 0.0020816787146031857f, 0.00192526844330132f, 0.001954703824594617f, 0.0023846321273595095f, 0.002047694753855467f, 0.0008966010063886642f, 0.001848400104790926f, 0.0025750750210136175f, 0.0017744919750839472f, 0.0014469935558736324f, 0.0024403769057244062f, 0.002809485187754035f, 0.0013832872500643134f, 0.0023764274083077908f, 0.001897509559057653f, 0.0020533474162220955f, 0.001333550550043583f, 0.001667646924033761f, 0.0022595555055886507f, 0.002239934401586652f, 0.0014834558824077249f, 0.0016196217620745301f, 0.0018951264210045338f, 0.0014413829194381833f, 0.0035075063351541758f, 0.0015989452367648482f, 0.0017862645909190178f, 0.0015354162314906716f, 0.0012861259747296572f, 0.002606382127851248f, 0.0018475884571671486f, 0.0021568015217781067f, 0.0014045815914869308f, 0.001904851640574634f, 0.0009454753017053008f, 0.001811349531635642f, 0.001269098254851997f, 0.0020709873642772436f, 0.0017045706044882536f, 0.002795736538246274f, 0.0019680161494761705f, 0.0029553258791565895f, 0.0017466673161834478f, 0.0017581284046173096f, 0.001908144331537187f, 0.001744988257996738f, 0.002456644782796502f, 0.0017286216607317328f, 0.0018776899669319391f, 0.0018178685568273067f, 0.0012624048395082355f, 0.0015915611293166876f, 0.0015030953800305724f, 0.002029050374403596f, 0.0016694049118086696f, 0.0012988736853003502f, 0.002637826604768634f, 0.0012880584690719843f, 0.0020908128935843706f, 0.0016017650486901402f, 0.0017822994850575924f, 0.001980943139642477f, 0.0015254482859745622f, 0.002021176042035222f, 0.0017879982478916645f, 0.0014781150966882706f, 0.0022675723303109407f, 0.0017027022549882531f, 0.0010445661609992385f, 0.0016432743286713958f, 0.00240293238312006f, 0.001757658552378416f, 0.0021736768539994955f, 0.0017399085918441415f, 0.0021763688419014215f, 0.0017441136296838522f, 0.0002297113387612626f, 0.002243001712486148f, 0.0019140325020998716f, 0.0019247177988290787f, 0.001889496110379696f, 0.0022460813634097576f, 0.0025721609126776457f, 0.0018559977179393172f, 0.0020053673069924116f, 0.0016119151841849089f, 0.0017952506896108389f, 0.001297859475016594f, 0.0020191690418869257f, 0.001554751768708229f, 0.0016361442394554615f, 0.002685838844627142f, 0.0019340651342645288f, 0.0022353173699229956f, 0.001612471416592598f, 0.0014631951926276088f, 0.0014544016448780894f, 0.0009642615914344788f, 0.0017833537422120571f, 0.0014348895056173205f, 0.0020301062613725662f, 0.0023981230333447456f, 0.002937472891062498f, 0.0016210124595090747f, 0.001113627920858562f, 0.0028077622409909964f, 0.001507460605353117f, 0.00031860428862273693f, 0.0019646952860057354f, 0.001974720973521471f, 0.0014761327765882015f, 0.0016329353675246239f, 0.001879938063211739f, 0.0014727881643921137f, 0.0010666430462151766f, 0.001922035589814186f, 0.002188366372138262f, 0.0020645540207624435f, 0.002022067317739129f, 0.0024771676398813725f, 0.0012551841791719198f, 0.0017724254867061973f, 0.0023635011166334152f, 0.0022282954305410385f, 0.0027399470563977957f, 0.0013582443352788687f, 0.002104314975440502f, 0.0022823140025138855f, 0.0019723467994481325f, 0.0025627664290368557f, 0.0017474453197792172f, 0.0014469794696196914f, 0.00022908717801328748f, 0.0017241246532648802f, 0.0014859967632219195f, 0.002340516075491905f, 0.0020082644186913967f, 0.002336010802537203f, 0.0020531576592475176f, 0.00011713618005160242f, 0.002263891976326704f, 0.001510969246737659f, 0.002236355794593692f, 0.0019950279965996742f, 0.0018543695332482457f, 0.0018523799953982234f, 0.0017033236799761653f, 0.0023812579456716776f, 0.0022663220297545195f, 0.0023836158215999603f, 0.0006612640572711825f, 0.0024083422031253576f, 0.002358974190428853f, 0.0021779926028102636f, 0.0026657560374587774f, 0.0014468611916527152f, 0.0018949193181470037f, 0.001450513955205679f, 0.001694829436019063f, 0.0014094767393544316f, 0.002021182794123888f, 0.0024986646603792906f, 0.0021723757963627577f, 0.001051537343300879f, 0.00172246596775949f, 0.0023933262564241886f, 0.002233893843367696f, 0.0020477687940001488f, 0.001921358285471797f, 0.0016531290020793676f, 0.0018188816029578447f, 0.0022860392928123474f, 0.0015796778025105596f, 0.0022179961670190096f, 0.0021490617655217648f, 0.0013883401406928897f, 0.0015482297167181969f, 0.002358185825869441f, 0.0026117407251149416f, 0.0027050357311964035f, 0.001025587203912437f, 0.001393292797729373f, 0.002333428943529725f, 0.0015704086981713772f, 0.0014451470924541354f, 0.0013494363520294428f, 0.0018371385522186756f, 0.0017850609729066491f, 0.0020284492056816816f, 0.0015715064946562052f, 0.0025013491977006197f, 0.0021612760610878468f, 0.0023040538653731346f, 0.0014795006718486547f, 0.0023127200547605753f, 0.001568180974572897f, 0.0015502189053222537f, 0.0015649835113435984f, 0.002068013185635209f, 0.0005582040175795555f, 0.001134816906414926f, 0.002350396243855357f, 0.002300434047356248f, 0.0014543236466124654f, 0.0021078167483210564f, 0.002467544050887227f, 0.001913391868583858f, 0.002410906134173274f, 0.0019009311217814684f, 0.0016956707695499063f, 0.001865869271568954f, 0.0023515040520578623f, 0.0020885965786874294f, 0.002239619381725788f, 0.002062584273517132f, 0.000952462141867727f, 0.0017365621170029044f, 0.0021750556770712137f, 0.0017135848756879568f, 0.0025417704600840807f, 0.00142375857103616f, 0.0015732983592897654f, 0.0012565450742840767f, 0.0013887262903153896f, 0.0015567447990179062f, 0.0018712570890784264f, 0.00205731182359159f, 0.001412697252817452f, 0.0032214371021836996f, 0.0022441940382122993f, 0.0018497062847018242f, 0.0020501588005572557f, 0.0016299361595883965f, 0.0031429098453372717f, 0.0026713621336966753f, 0.0021552664693444967f, 0.0020046934951096773f, 0.0016009536338970065f, 0.0017533769132569432f, 0.0017847158014774323f, 0.0017062792321667075f, 0.0015951073728501797f, 0.0008698404999449849f, 0.0020786370150744915f, 0.0022006824146956205f, 0.0017856777412816882f, 0.001757790450938046f, 0.002210657810792327f, 0.0018989191157743335f, 0.002241207752376795f, 0.001216141157783568f, 0.0016487878747284412f, 0.0019141952507197857f, 0.0021265391260385513f, 0.0012517014984041452f, 0.0028942644130438566f, 0.0024047866463661194f, 0.002300748834386468f, 0.0026301173493266106f, 0.0019290369236841798f, 0.0022243321873247623f, 0.0020317661110311747f, 0.0019160170340910554f, 0.002015233039855957f, 0.0010852456325665116f, 0.0016835667192935944f, 0.0020098977256566286f, 0.0021267517004162073f, 0.0017180072609335184f, 0.0023318289313465357f, 0.0014278249582275748f, 0.0017208713106811047f, 0.0018787513254210353f, 0.0019186523277312517f, 0.001889719977043569f, 0.002489674836397171f, 0.0015034592943266034f, 0.0024693519808351994f, 0.001773279975168407f, 0.0016881185583770275f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #92 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_81_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007099838461726904f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #93 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_81_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0037232348695397377f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #94 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_81_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 378,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.012209959328174591f, 0.007808442693203688f, 0.00820768903940916f, 0.0154923927038908f, 0.0070917727425694466f, 0.012671560980379581f, 0.013315023854374886f, 0.0070394957438111305f, 0.008638305589556694f, 0.008458586409687996f, 0.008259368129074574f, 0.009874163195490837f, 0.01034349575638771f, 0.008348903618752956f, 0.006250387988984585f, 0.004383039195090532f, 0.005235807038843632f, 0.007418000604957342f, 0.011021897196769714f, 0.010138588957488537f, 0.005936347413808107f, 0.00833843182772398f, 0.011157799512147903f, 0.009391505271196365f, 0.011313791386783123f, 0.00952092744410038f, 0.008438498713076115f, 0.008799556642770767f, 0.00488790450617671f, 0.005436418578028679f, 0.008119183592498302f, 0.008017592132091522f, 0.0051495954394340515f, 0.011509913019835949f, 0.009053830988705158f, 0.010293063707649708f, 0.007843032479286194f, 0.0067564016208052635f, 0.013005999848246574f, 0.009620925411581993f, 0.007220971863716841f, 0.007439830340445042f, 0.003954954911023378f, 0.01106558833271265f, 0.010639416053891182f, 0.011377457529306412f, 0.013371248729526997f, 0.007197415456175804f, 0.007490596268326044f, 0.011394576169550419f, 0.008910092525184155f, 0.0009684238466434181f, 0.014318392612040043f, 0.0085807666182518f, 0.008294815197587013f, 0.010103180073201656f, 0.010240785777568817f, 0.011961463838815689f, 0.006003519520163536f, 0.010580467991530895f, 0.006665654946118593f, 0.006722284946590662f, 0.01889520324766636f, 0.005880667362362146f, 0.007678275927901268f, 0.00925413891673088f, 0.005674086976796389f, 0.005313699599355459f, 0.0156716275960207f, 0.011593572795391083f, 0.015216344967484474f, 0.009806317277252674f, 0.008618810214102268f, 0.009167869575321674f, 0.009900433011353016f, 0.00883497018367052f, 0.005399282556027174f, 0.00911971740424633f, 0.0069722565822303295f, 0.009512558579444885f, 0.00623753247782588f, 0.0072545395232737064f, 0.006799408700317144f, 0.007929330691695213f, 0.01847933419048786f, 0.009306070394814014f, 0.004663738422095776f, 0.009158647619187832f, 0.010564997792243958f, 0.00983430165797472f, 0.010139348916709423f, 0.007385500706732273f, 0.009672037325799465f, 0.008029652759432793f, 0.011342373676598072f, 0.009961201809346676f, 0.007821780629456043f, 0.010409441776573658f, 0.004883114714175463f, 0.007457403931766748f, 0.004848385229706764f, 0.007931067608296871f, 0.009398728609085083f, 0.007382858078926802f, 0.011554684489965439f, 0.005787956528365612f, 0.004986955784261227f, 0.0052293469198048115f, 0.011894709430634975f, 0.006035726983100176f, 0.0066129774786531925f, 0.009548560716211796f, 0.011492106132209301f, 0.009366709738969803f, 0.011859911493957043f, 0.010180501267313957f, 0.009623170830309391f, 0.008736436255276203f, 0.007898559793829918f, 0.010612272657454014f, 0.01334721315652132f, 0.015754902735352516f, 0.012767074629664421f, 0.011647988110780716f, 0.01565837673842907f, 0.0076653556898236275f, 0.005392309278249741f, 0.008006961084902287f, 0.010232985951006413f, 0.008953175507485867f, 0.01066175103187561f, 0.004614720586687326f, 0.005479202140122652f, 0.006524082273244858f, 0.008141865022480488f, 0.010786845348775387f, 0.010712678544223309f, 0.017820460721850395f, 0.008213842287659645f, 0.0074282456189394f, 0.014669530093669891f, 0.010141619481146336f, 0.010468080639839172f, 0.008613630197942257f, 0.00813385285437107f, 0.012477251701056957f, 0.007303862366825342f, 0.007383953779935837f, 0.013123507611453533f, 0.01218587625771761f, 0.010061913169920444f, 0.005420506466180086f, 0.010843642987310886f, 0.0065258159302175045f, 0.01133060734719038f, 0.012899470515549183f, 0.0074173458851873875f, 0.005246532149612904f, 0.011675276793539524f, 0.008567048236727715f, 0.0037488173693418503f, 0.005233952309936285f, 0.013525761663913727f, 0.006427084561437368f, 0.01028029341250658f, 0.00790717825293541f, 0.008974396623671055f, 0.010699562728404999f, 0.008779747411608696f, 0.010067119263112545f, 0.008812390267848969f, 0.009779599495232105f, 0.004212397616356611f, 0.011286024004220963f, 0.014948767609894276f, 0.007643901277333498f, 0.00879655685275793f, 0.010043667629361153f, 0.00753898685798049f, 0.012856061570346355f, 0.007549119647592306f, 0.01209977176040411f, 0.0070151397958397865f, 0.011865952052175999f, 0.009988067671656609f, 0.010101397521793842f, 0.010494553484022617f, 0.010396118275821209f, 0.004805701784789562f, 0.004348754417151213f, 0.012886694632470608f, 0.008805888704955578f, 0.012933503836393356f, 0.009479044936597347f, 0.00885747466236353f, 0.009381422773003578f, 0.009515889920294285f, 0.006588937249034643f, 0.006259327754378319f, 0.0060714189894497395f, 0.010899659246206284f, 0.005577698815613985f, 0.004538081120699644f, 0.006257826462388039f, 0.008270821534097195f, 0.016863709315657616f, 0.008508636616170406f, 0.007145227398723364f, 0.008015000261366367f, 0.011605246923863888f, 0.009595547802746296f, 0.011478888802230358f, 0.008759846910834312f, 0.007796174846589565f, 0.010944433510303497f, 0.010255482979118824f, 0.006701611448079348f, 0.008783558383584023f, 0.011106718331575394f, 0.010092515498399734f, 0.009525415487587452f, 0.008059636689722538f, 0.005654435604810715f, 0.01588822714984417f, 0.007597641088068485f, 0.008570601232349873f, 0.00870612170547247f, 0.009243026375770569f, 0.0111811812967062f, 0.010540899820625782f, 0.009814686141908169f, 0.0041971574537456036f, 0.0074888113886117935f, 0.007837783545255661f, 0.00803243089467287f, 0.011277429759502411f, 0.0070041934959590435f, 0.002135257003828883f, 0.012087519280612469f, 0.011298622004687786f, 0.010806194506585598f, 0.007910910062491894f, 0.010989314876496792f, 0.008815515786409378f, 0.009706608019769192f, 0.008073178119957447f, 0.004895578138530254f, 0.0080811632797122f, 0.007186169736087322f, 0.011173396371304989f, 0.014533217065036297f, 0.009202668443322182f, 0.007920980453491211f, 0.01212679035961628f, 0.009554613381624222f, 0.00789693184196949f, 0.006586384028196335f, 0.005692335776984692f, 0.011352949775755405f, 0.01158579159528017f, 0.006016809958964586f, 0.007388557773083448f, 0.009527587331831455f, 0.007979141548275948f, 0.00987736415117979f, 0.006543441209942102f, 0.011168806813657284f, 0.01094451267272234f, 0.009803751483559608f, 0.005343166179955006f, 0.01075170747935772f, 0.009891493245959282f, 0.007391433231532574f, 0.010736960917711258f, 0.005590350832790136f, 0.008833537809550762f, 0.008017278276383877f, 0.006043552421033382f, 0.009066981263458729f, 0.007702259346842766f, 0.007728433236479759f, 0.012185185216367245f, 0.0135889183729887f, 0.006760807707905769f, 0.005231716204434633f, 0.0096196960657835f, 0.00892634131014347f, 0.008184337988495827f, 0.01767856813967228f, 0.006547490134835243f, 0.00521229300647974f, 0.0052082170732319355f, 0.007463243789970875f, 0.005806915462017059f, 0.007591971196234226f, 0.010805715806782246f, 0.010626017116010189f, 0.0042610871605575085f, 0.02144804410636425f, 0.011510961689054966f, 0.009484069421887398f, 0.008497441187500954f, 0.0050650713965296745f, 0.009183201938867569f, 0.008578873239457607f, 0.009056753478944302f, 0.007324052508920431f, 0.014613301493227482f, 0.008141916245222092f, 0.0053099081851542f, 0.017155563458800316f, 0.009401638992130756f, 0.0123998261988163f, 0.010848542675375938f, 0.009353521279990673f, 0.009174177423119545f, 0.010556215420365334f, 0.007335197180509567f, 0.00996849313378334f, 0.011590701527893543f, 0.011212578043341637f, 0.006532783154398203f, 0.010101493448019028f, 0.008195150643587112f, 0.00825770478695631f, 0.017188899219036102f, 0.005202234257012606f, 0.00997193343937397f, 0.0054602352902293205f, 0.009361976757645607f, 0.008293579332530499f, 0.005567042622715235f, 0.007149913348257542f, 0.00947318784892559f, 0.00566302053630352f, 0.014771902933716774f, 0.006709583103656769f, 0.009925423189997673f, 0.007831835187971592f, 0.009079944342374802f, 0.017810653895139694f, 0.009418869391083717f, 0.008795172907412052f, 0.011199695989489555f, 0.007619790267199278f, 0.010122162289917469f, 0.01076466590166092f, 0.007055582012981176f, 0.00808462593704462f, 0.007782937027513981f, 0.01024792343378067f, 0.01238410547375679f, 0.008012359961867332f, 0.008006086573004723f, 0.007434953469783068f, 0.012002422474324703f, 0.010277075693011284f, 0.010360093787312508f, 0.00903696846216917f, 0.008686208166182041f, 0.01092845480889082f, 0.00873792264610529f, 0.00935642421245575f, 0.011007948778569698f, 0.012013276107609272f, 0.008152621798217297f, 0.007406998425722122f, 0.01130062248557806f, 0.009410948492586613f, 0.007984989322721958f, 0.009707431308925152f, 0.00832128431648016f, 0.011500278487801552f, 0.009430191479623318f, 0.009757976047694683f, 0.004770675208419561f, 0.013260742649435997f, 0.010405100882053375f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #95 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_82_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.01681201532483101f),
    AI_PACK_INTQ_ZP(-11)))

/* Int quant #96 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_82_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 105,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0036470352206379175f, 0.0037388140335679054f, 0.0034088788088411093f, 0.00463823601603508f, 0.006215550005435944f, 0.004125427454710007f, 0.003367798402905464f, 0.0033499370329082012f, 0.0034093032591044903f, 0.0038260845467448235f, 0.004641622770577669f, 0.004019150044769049f, 0.0038850526325404644f, 0.0035525967832654715f, 0.003493574680760503f, 0.003913689870387316f, 0.0036889694165438414f, 0.005712465848773718f, 0.003967784345149994f, 0.003376316512003541f, 0.005299955140799284f, 0.004800974391400814f, 0.00459034601226449f, 0.003858639160171151f, 0.003463862696662545f, 0.0029513821937143803f, 0.003464240813627839f, 0.0026279394514858723f, 0.004204520024359226f, 0.0030993022955954075f, 0.0029971105977892876f, 0.0039659966714680195f, 0.004489818122237921f, 0.004169294610619545f, 0.004115529824048281f, 0.004120593890547752f, 0.0040525165386497974f, 0.003928074613213539f, 0.00308828242123127f, 0.0038792903069406748f, 0.004111985210329294f, 0.00406697578728199f, 0.005326667334884405f, 0.0032640870194882154f, 0.006372468080371618f, 0.003497245954349637f, 0.0031325945165008307f, 0.0040444061160087585f, 0.0037871403619647026f, 0.003679095534607768f, 0.003822504309937358f, 0.003687350545078516f, 0.004115923773497343f, 0.0037363034207373857f, 0.004434079397469759f, 0.003300661453977227f, 0.004744442645460367f, 0.004852626472711563f, 0.004080813843756914f, 0.0042223380878567696f, 0.004411895759403706f, 0.004480217583477497f, 0.0031687968876212835f, 0.00323059456422925f, 0.004177683498710394f, 0.004204535856842995f, 0.005318989045917988f, 0.005487971939146519f, 0.0039571961387991905f, 0.00481144106015563f, 0.0037793165538460016f, 0.003681628033518791f, 0.0025428745429962873f, 0.004318466875702143f, 0.004514307714998722f, 0.0036479607224464417f, 0.003545411629602313f, 0.004534425213932991f, 0.004057126585394144f, 0.003840602235868573f, 0.003453910117968917f, 0.00401664525270462f, 0.0035763150081038475f, 0.004367338493466377f, 0.0034248586744070053f, 0.004785651341080666f, 0.003827612614259124f, 0.0035113913472741842f, 0.0033891266211867332f, 0.003177038859575987f, 0.0028755131643265486f, 0.0038591530174016953f, 0.0044676330871880054f, 0.003681556787341833f, 0.004691290203481913f, 0.004154237452894449f, 0.0031952315475791693f, 0.004019474610686302f, 0.004502104129642248f, 0.004176463931798935f, 0.003737222868949175f, 0.004949556663632393f, 0.004541456233710051f, 0.0038117298390716314f, 0.0030066377948969603f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #97 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_83_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.018844066187739372f),
    AI_PACK_INTQ_ZP(-27)))

/* Int quant #98 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_83_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 630,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0016074312152341008f, 0.0016834302805364132f, 0.0010022255592048168f, 0.0011794865131378174f, 0.0016499655321240425f, 0.0015170085243880749f, 0.0002869012823794037f, 0.0017858456121757627f, 0.001699112937785685f, 0.0014501482946798205f, 0.001044951262883842f, 0.0017254077829420567f, 0.0014240260934457183f, 0.001577076269313693f, 0.0014714710414409637f, 0.0013337217969819903f, 0.0013331945519894361f, 0.001636094180867076f, 0.0010718462290242314f, 0.0010054042795673013f, 0.0020602759905159473f, 0.000723205623216927f, 0.0014781738864257932f, 0.00014551731874234974f, 0.0002077450044453144f, 0.001460881670936942f, 0.0012358464300632477f, 0.002264518290758133f, 0.0012420398415997624f, 0.001368761993944645f, 0.0009013553499244153f, 0.0016660037217661738f, 0.0015991064719855785f, 0.0011701772455126047f, 0.0013817856088280678f, 0.0018847002647817135f, 0.0010393209522590041f, 0.0014126376481726766f, 0.0016796864802017808f, 0.0011986689642071724f, 0.0014876751229166985f, 0.001693498226813972f, 0.0017222445458173752f, 0.0014440563973039389f, 0.0022133290767669678f, 0.0011779452906921506f, 0.0011861573439091444f, 0.0015459982678294182f, 0.0019142193486914039f, 0.0012354966020211577f, 0.0013777065323665738f, 0.0009413642110303044f, 0.0015181187773123384f, 0.0013596552889794111f, 0.0010169126326218247f, 0.0014861036324873567f, 0.0016234304057434201f, 0.0020119701512157917f, 0.00015399963012896478f, 0.0013876775046810508f, 0.0012515663402155042f, 0.0012704069958999753f, 0.002041209489107132f, 0.0013219233369454741f, 0.0012749758316203952f, 0.0018831377383321524f, 0.0011360413627699018f, 0.0013890062691643834f, 0.00113491655793041f, 0.0015423411969095469f, 0.0015896247932687402f, 0.00027762469835579395f, 0.0010977202327921987f, 0.001714229234494269f, 0.0010814719134941697f, 0.0017227043863385916f, 0.0011428567813709378f, 0.0014549379702657461f, 5.3930332796880975e-05f, 0.0013725567841902375f, 0.0014241281896829605f, 0.0011991749051958323f, 0.0012880397262051702f, 0.0014680682215839624f, 0.0014067621668800712f, 0.0018291586311534047f, 0.0013999359216541052f, 0.00188783323392272f, 0.0013493574224412441f, 0.0012658764608204365f, 0.001404265291057527f, 0.0016462024068459868f, 0.0010530559811741114f, 0.0015759019879624248f, 0.0012504664482548833f, 0.0013316982658579946f, 0.0014441137900575995f, 0.0012997663579881191f, 0.0017126898746937513f, 0.0016595481429249048f, 0.0010854253778234124f, 0.0015306761488318443f, 0.0016089415876194835f, 0.000996564980596304f, 0.0010364431655034423f, 0.001151947770267725f, 0.0012632511788979173f, 0.0016551034059375525f, 0.0016724762972444296f, 0.0011831533629447222f, 0.0015795332146808505f, 0.001385871204547584f, 0.0014919504756107926f, 0.001200858037918806f, 0.0012889632489532232f, 0.0018257570918649435f, 0.0001445765810785815f, 0.0011364275123924017f, 0.001206027576699853f, 0.00020758593745995313f, 0.0012115464778617024f, 0.0014215552946552634f, 0.0016990489093586802f, 0.0012904003961011767f, 0.0014327798271551728f, 0.0016967394622042775f, 0.001807737397029996f, 0.001058640773408115f, 0.0011746068485081196f, 0.001527804066427052f, 0.0008179161231964827f, 0.0013065978419035673f, 0.001626423909328878f, 0.0010385819477960467f, 0.0013857800513505936f, 0.0014014731859788299f, 0.0012762380065396428f, 0.001345271011814475f, 0.001544762053526938f, 0.0018586820224300027f, 0.001504615880548954f, 0.0015856968238949776f, 0.001079313107766211f, 0.0012040995061397552f, 0.0016176115022972226f, 0.001972618978470564f, 0.00011527031165314838f, 0.0013183954870328307f, 0.0010595554485917091f, 0.0021125003695487976f, 9.820592094911262e-05f, 0.00151384889613837f, 0.0010688481852412224f, 0.0003400072455406189f, 0.001060044625774026f, 0.001566700404509902f, 0.001200484693981707f, 0.001363644958473742f, 0.001303980709053576f, 0.001456555211916566f, 0.0012345198774710298f, 0.001234722207300365f, 0.0014417998027056456f, 0.0012795032234862447f, 0.0013865816872566938f, 0.0016201629769057035f, 0.00128196831792593f, 0.0013704802840948105f, 0.001415139064192772f, 0.0013917492469772696f, 0.0015617461176589131f, 0.0014111385680735111f, 0.0015399637632071972f, 0.001285260426811874f, 0.0019387253560125828f, 0.0015144117642194033f, 0.00019458415044937283f, 0.0015506332274526358f, 0.0013298015110194683f, 0.001597574562765658f, 0.001207188586704433f, 0.001238061930052936f, 0.00129578891210258f, 0.0018362202681601048f, 0.0013088176492601633f, 0.001173930591903627f, 0.0011684414930641651f, 0.0013829146046191454f, 0.001246548956260085f, 0.0013408602681010962f, 0.0010499994968995452f, 0.001587458304129541f, 0.0012683974346145988f, 0.0016517277108505368f, 0.0017630035290494561f, 0.001060227514244616f, 0.0013791191158816218f, 0.001315400586463511f, 0.0016480498015880585f, 0.0012926205527037382f, 0.0014776182360947132f, 0.001160964253358543f, 0.0008035626378841698f, 0.0013386958744376898f, 0.0013908840483054519f, 0.0018088305369019508f, 0.0015636789612472057f, 0.0012308211298659444f, 0.0007120262016542256f, 0.0009643423254601657f, 0.001407361589372158f, 0.0015856578247621655f, 0.001189368893392384f, 0.001522229751572013f, 0.0013270436320453882f, 0.0011268071830272675f, 0.0015827439492568374f, 0.0012319539673626423f, 0.002053158590570092f, 0.0023521012626588345f, 0.0008914462523534894f, 0.00026239833096042275f, 0.0013738941634073853f, 0.0017123980214819312f, 0.000751932559069246f, 0.0012503486359491944f, 0.0016302014701068401f, 0.0013658624375239015f, 0.00011208992509637028f, 0.00147626840043813f, 0.0020092008635401726f, 0.0015798518434166908f, 0.001586075872182846f, 0.0011619147844612598f, 0.001316095469519496f, 0.0015825428999960423f, 0.0018989093368873f, 0.0013834320707246661f, 0.0016489035915583372f, 0.00151354621630162f, 0.00020817956828977913f, 0.001910728053189814f, 0.0002566126058809459f, 0.0011844361433759332f, 0.0014267931692302227f, 0.0012745637213811278f, 0.00011810025171143934f, 0.0015096256975084543f, 0.0015787964221090078f, 0.0016134100733324885f, 9.204512753058225e-05f, 0.001154838944785297f, 0.0012474776012822986f, 0.0017073348863050342f, 0.0010906609240919352f, 0.001998348394408822f, 0.0003692037134896964f, 0.0009104573982767761f, 0.0010960217332467437f, 0.0011348408879712224f, 0.001195423654280603f, 0.0015095726121217012f, 0.0011443885741755366f, 0.0012502968311309814f, 0.0014240429736673832f, 0.002046409295871854f, 0.0015357439406216145f, 0.0013219338143244386f, 0.001537923002615571f, 0.0015673318412154913f, 0.001031511346809566f, 0.0018682536901906133f, 0.001126363524235785f, 0.0013896578457206488f, 0.0019381046295166016f, 8.730454283067957e-05f, 0.0012268928112462163f, 0.001208375790156424f, 0.0015068199718371034f, 0.001710707787424326f, 0.0014071917394176126f, 0.0018019065028056502f, 0.0011729210382327437f, 0.0014165715547278523f, 0.0001442378998035565f, 0.00017386967374477535f, 0.001501636696048081f, 0.0019926317036151886f, 0.0016611245227977633f, 0.00026411304133944213f, 0.0016000834293663502f, 0.0015808426542207599f, 0.00135124777443707f, 0.0015903563471511006f, 0.0011029639281332493f, 0.0018219248158857226f, 0.0012112519470974803f, 0.0014518271200358868f, 0.0014518587850034237f, 0.0015889207134023309f, 0.0011256786528974771f, 0.0011744258226826787f, 0.0020893518812954426f, 0.001064398791640997f, 0.00153193564619869f, 0.0012392052449285984f, 0.0021977010183036327f, 0.0016640285030007362f, 0.0012308720033615828f, 0.0012448247289285064f, 0.0020573297515511513f, 0.0010787304490804672f, 0.0013763548340648413f, 0.0015723860124126077f, 0.00018862681463360786f, 0.0014441469684243202f, 0.0013245134614408016f, 0.001389790209941566f, 0.00141583860386163f, 0.0013769358629360795f, 0.0012321220710873604f, 0.0015938730211928487f, 0.0020815355237573385f, 0.0010139906080439687f, 0.0016669995384290814f, 0.0015848038019612432f, 0.0016086352989077568f, 0.0015226134564727545f, 0.0015237043844535947f, 0.001516037853434682f, 0.0015827195020392537f, 0.0011989044724032283f, 0.001650086254812777f, 0.0011139244306832552f, 0.00010016451415140182f, 0.0012307284632697701f, 0.0012305951677262783f, 0.0013538486091420054f, 0.0015290639130398631f, 0.0004273134982213378f, 0.0014355366583913565f, 0.0014992284122854471f, 0.0016223996644839644f, 0.001537285395897925f, 0.0010681721614673734f, 0.00148082769010216f, 0.0019845811184495687f, 0.00012991667608730495f, 0.001479283906519413f, 0.0009008355555124581f, 0.0012682090746238828f, 0.001600571908056736f, 0.0014956347877159715f, 0.001394792809151113f, 0.0013547542039304972f, 0.0014806768158450723f, 0.0014310394180938601f, 0.0015603589126840234f, 0.0012920100707560778f, 0.0010158612858504057f, 0.0016324423486366868f, 0.0016261975979432464f, 0.0014319989131763577f, 0.00015724798140581697f, 0.0011909843888133764f, 0.0018658528570085764f, 0.0012151492992416024f, 0.001208269502967596f, 0.0013924838276579976f, 0.0013704801676794887f, 8.754197915550321e-05f, 0.00116670539136976f, 0.0013448601821437478f, 0.0016186968423426151f, 0.0012486218474805355f, 0.0006150727858766913f, 0.0012444142485037446f, 0.0014748497633263469f, 0.0012373384088277817f, 0.000842272536829114f, 0.0017843757523223758f, 0.001306104357354343f, 0.0018208909314125776f, 0.0017449900042265654f, 0.0011766725219786167f, 0.0010532132582738996f, 0.0020044189877808094f, 0.001400316716171801f, 0.0014098607935011387f, 0.0019765214528888464f, 0.0012127076042816043f, 0.001749292016029358f, 0.0011377284536138177f, 0.0013085277751088142f, 0.0017421615775674582f, 0.001190698822028935f, 0.0015264136018231511f, 0.0012456675758585334f, 0.0013355585979297757f, 0.001297645503655076f, 0.001218771911226213f, 0.0013697071699425578f, 0.0018077513668686152f, 0.0012895246036350727f, 0.0007973912870511413f, 8.834627078613266e-05f, 0.0016259426483884454f, 0.001516213407739997f, 0.001531047630123794f, 0.001101082656532526f, 0.0012163869105279446f, 0.0014886631397530437f, 0.0017936150543391705f, 0.0013904451625421643f, 0.0014898296212777495f, 0.0011801233049482107f, 0.0013709192862734199f, 0.0010317156556993723f, 0.001557432347908616f, 0.001439466723240912f, 0.0016990844160318375f, 0.0012741447426378727f, 0.0010563317919149995f, 0.0015280742663890123f, 0.0010534346802160144f, 0.00034544599475339055f, 0.001795987132936716f, 0.0018457495607435703f, 0.0014599774731323123f, 0.0018091610400006175f, 0.0014145340537652373f, 0.0011189193464815617f, 0.0013439765898510814f, 0.000926838256418705f, 0.0015157300513237715f, 0.0015235502505674958f, 0.001431061769835651f, 0.0015344623243436217f, 0.0012622314970940351f, 0.001303431810811162f, 0.0013522709487006068f, 9.880357538349926e-05f, 0.0018718700157478452f, 6.972431583562866e-05f, 0.00142646802123636f, 0.0013863922795280814f, 0.0011931295739486814f, 0.0013334816321730614f, 0.0011120539857074618f, 0.001582040567882359f, 0.0016882407944649458f, 0.0017103159334510565f, 0.0009409018093720078f, 0.0021087410859763622f, 0.0015117889270186424f, 0.0017027732683345675f, 0.0011407602578401566f, 0.0015796918887645006f, 0.0019040986662730575f, 0.0003410836507100612f, 0.0013163003604859114f, 0.001496237120591104f, 0.0009861609432846308f, 0.0014807275729253888f, 0.0014589177444577217f, 0.0015662586083635688f, 0.000713650428224355f, 0.0015039060963317752f, 7.366493809968233e-05f, 0.0010422900086268783f, 0.001583965145982802f, 0.0008887352887541056f, 0.0014941621338948607f, 0.001779964310117066f, 0.0013385453494265676f, 0.0017453113105148077f, 0.0015759197995066643f, 0.001078713103197515f, 0.0014331542188301682f, 0.0014810883440077305f, 0.001609727623872459f, 0.0016304501332342625f, 0.0009555008145980537f, 0.0014562912983819842f, 0.0009998091263696551f, 0.0014658832224085927f, 0.001236304990015924f, 0.0013132025487720966f, 0.001648875419050455f, 0.0012298664078116417f, 0.00016377166321035475f, 0.0014099960681051016f, 0.0015809433534741402f, 0.0016682050190865993f, 0.0014993594959378242f, 0.0021765984129160643f, 0.0019235380459576845f, 0.001181363477371633f, 0.0012197105679661036f, 0.001538117416203022f, 0.0015535413986071944f, 0.0014358285116031766f, 0.0015536408172920346f, 0.0012176540913060308f, 0.0020495126955211163f, 0.001253714901395142f, 0.0015580503968521953f, 0.00010485268285265192f, 0.0016984677640721202f, 0.0012683274690061808f, 0.0015607272507622838f, 0.0008179942960850894f, 0.0011465138522908092f, 0.001922474941238761f, 0.001080853515304625f, 8.201663149520755e-05f, 0.001605380792170763f, 0.001734154880978167f, 0.001396193983964622f, 7.386090146610513e-05f, 0.0007365565397776663f, 0.0010153398616239429f, 0.001220810692757368f, 0.001409931224770844f, 0.001198507728986442f, 0.001554940827190876f, 0.001317047979682684f, 0.001424778951331973f, 0.0010900202905759215f, 0.0021140838507562876f, 0.0014276772271841764f, 0.0014010164886713028f, 0.0015224461676552892f, 0.001744715147651732f, 0.00019273422367405146f, 0.0011987709440290928f, 0.0015706476988270879f, 0.0014470849419012666f, 0.0008899389067664742f, 0.0011270421091467142f, 0.0013879388570785522f, 0.001299817580729723f, 0.0016019309405237436f, 0.0018819774268195033f, 0.0011216787388548255f, 0.001715026912279427f, 0.0013630591565743089f, 0.0012059876462444663f, 0.0002728106628637761f, 0.0017003865214064717f, 0.0010718349367380142f, 0.0011812663869932294f, 0.0014316345332190394f, 0.0017536835512146354f, 0.0012546342331916094f, 0.0016752495430409908f, 0.0014663294423371553f, 0.0013430888066068292f, 0.0015932671958580613f, 0.0010966979898512363f, 0.001916083274409175f, 0.0015037362463772297f, 0.0008866678108461201f, 0.0013791500823572278f, 0.0017121159471571445f, 0.0021577738225460052f, 0.0015731287421658635f, 0.0014813857851549983f, 0.0013594033662229776f, 0.0015959258889779449f, 0.0013909940607845783f, 0.001847189967520535f, 0.0012247456470504403f, 0.0020008417777717113f, 0.0014048697194084525f, 0.001546249957755208f, 0.0011729624820873141f, 0.0013921912759542465f, 0.0014780017081648111f, 0.0016983478562906384f, 0.0013388217194005847f, 0.0020466886926442385f, 0.0012626120587810874f, 0.0013034528819844127f, 0.0019183660624548793f, 0.00028161387308500707f, 0.0012294379994273186f, 0.0014408874558284879f, 0.0013686417369171977f, 0.0013769345823675394f, 0.0011312071001157165f, 0.0014469001907855272f, 0.0017863563261926174f, 0.0017825629329308867f, 0.0013888988178223372f, 0.0014393302844837308f, 0.00019234642968513072f, 0.0009870085632428527f, 0.001529097557067871f, 0.0014244605554267764f, 0.001451553194783628f, 0.00159275543410331f, 0.0012128567323088646f, 0.001272941124625504f, 0.0012689913855865598f, 0.0019201445393264294f, 0.0018078054999932647f, 0.0003033059765584767f, 0.0012592208804562688f, 0.0012761963298544288f, 0.0013038426404818892f, 0.00133507268037647f, 0.0016399167943745852f, 0.0015872878720983863f, 0.0013568089343607426f, 0.0014970761258155107f, 0.0010297319386154413f, 0.0014029890298843384f, 0.001444654306396842f, 0.0013851559488102794f, 0.0013139977818354964f, 0.0017356923781335354f, 0.0018920166185125709f, 0.00015210543642751873f, 0.0011141272261738777f, 0.0017888451693579555f, 0.0014731520786881447f, 0.00018168191309086978f, 0.0010099561186507344f, 0.00012070557568222284f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #99 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_86_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0034209846053272486f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #100 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_86_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0022800425067543983f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #101 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_86_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 630,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.009358466602861881f, 0.004196395631879568f, 0.009420666843652725f, 0.007543967105448246f, 0.010331887751817703f, 0.013208474963903427f, 0.011894507333636284f, 0.004528820514678955f, 0.007486679591238499f, 0.007500745821744204f, 0.008834782987833023f, 0.010413817130029202f, 0.005103745963424444f, 0.012269586324691772f, 0.00755301583558321f, 0.011285451240837574f, 0.006580526940524578f, 0.011031717993319035f, 0.007208819501101971f, 0.00524820014834404f, 0.006457145791500807f, 0.006192678585648537f, 0.007556317374110222f, 0.0010432968847453594f, 0.012780320830643177f, 0.007646535988897085f, 0.006637148093432188f, 0.01000906527042389f, 0.01594340242445469f, 0.007769565097987652f, 0.0066186669282615185f, 0.006759864278137684f, 0.008985059335827827f, 0.007052233908325434f, 0.012296092696487904f, 0.006333724595606327f, 0.007127771154046059f, 0.008158506825566292f, 0.009752546437084675f, 0.006483359262347221f, 0.011495712213218212f, 0.007472869008779526f, 0.004498916212469339f, 0.010920139960944653f, 0.006598140113055706f, 0.008386874571442604f, 0.006271122954785824f, 0.012094068340957165f, 0.007021812722086906f, 0.010682547464966774f, 0.008288384415209293f, 0.01552403625100851f, 0.006844098214060068f, 0.008853806182742119f, 0.0057511343620717525f, 0.006678206846117973f, 0.007898726500570774f, 0.004380237776786089f, 0.004235418047755957f, 0.008420202881097794f, 0.010018019936978817f, 0.007630869280546904f, 0.008161664940416813f, 0.007271828129887581f, 0.00615177396684885f, 0.007973797619342804f, 0.009886751882731915f, 0.010673954151570797f, 0.007392293773591518f, 0.00383788556791842f, 0.012716925702989101f, 0.008356079459190369f, 0.010221689939498901f, 0.0120471166446805f, 0.006894493475556374f, 0.004344872664660215f, 0.009434055536985397f, 0.0036298022605478764f, 3.660488437162712e-05f, 0.004018296953290701f, 0.003605122212320566f, 0.009628824889659882f, 0.004717032425105572f, 0.007019320968538523f, 0.006026917602866888f, 0.007692377548664808f, 0.007269457448273897f, 0.007552546449005604f, 0.00825335644185543f, 0.011454043909907341f, 0.010481882840394974f, 0.012049142271280289f, 0.008672771044075489f, 0.003951388876885176f, 0.009070531465113163f, 0.008298859931528568f, 0.012601720169186592f, 0.005032836925238371f, 0.00447944225743413f, 0.01085131149739027f, 0.010705613531172276f, 0.007138960994780064f, 0.007639414630830288f, 0.012186447158455849f, 0.006631708703935146f, 0.008154565468430519f, 0.008561874739825726f, 0.004098053090274334f, 0.00885226670652628f, 0.007949341088533401f, 0.008089980110526085f, 0.011170837096869946f, 0.01199034322053194f, 0.005475766025483608f, 0.007542280945926905f, 0.007430541794747114f, 0.007108235731720924f, 0.0084312055259943f, 0.009618129581212997f, 0.013686749152839184f, 0.006247407756745815f, 0.011163902468979359f, 0.012112999334931374f, 0.006343276239931583f, 0.006776696071028709f, 0.00394930224865675f, 0.007871093228459358f, 0.0050079356878995895f, 0.009910816326737404f, 0.007727394811809063f, 0.007830921560525894f, 0.012411682866513729f, 0.006572061683982611f, 0.009286084212362766f, 0.010707919485867023f, 0.01270995195955038f, 0.00991513766348362f, 0.007226209621876478f, 0.007549330126494169f, 0.010364140383899212f, 0.007657630834728479f, 0.011113602668046951f, 0.00929112359881401f, 0.012871013022959232f, 0.008070427924394608f, 0.006266674492508173f, 0.0031966904643923044f, 0.0051922984421253204f, 0.008866889402270317f, 0.007803159765899181f, 3.742879562196322e-05f, 0.006142142694443464f, 0.010774528607726097f, 0.0027876582462340593f, 0.0036914588417857885f, 0.009065394289791584f, 0.00871355552226305f, 0.007394692394882441f, 0.006884163245558739f, 0.011393717490136623f, 0.014120854437351227f, 0.006432403344660997f, 0.008428232744336128f, 0.004329296760261059f, 0.007199992425739765f, 0.008243700489401817f, 0.0038190276827663183f, 0.0097474604845047f, 0.005082001909613609f, 0.008733576163649559f, 0.006476747803390026f, 0.006697612348943949f, 0.009201382286846638f, 0.008632449433207512f, 0.005371204577386379f, 0.0038205140735954046f, 0.002598007209599018f, 0.006737881805747747f, 0.008253257721662521f, 0.005668546073138714f, 0.010652927681803703f, 0.014672921039164066f, 0.011925190687179565f, 0.01121823862195015f, 0.00945599190890789f, 0.0034073712304234505f, 0.008447029627859592f, 0.008762864395976067f, 0.007467476185411215f, 0.006831261329352856f, 0.011417063884437084f, 0.008083020336925983f, 0.010323292575776577f, 0.007816633209586143f, 0.006934545934200287f, 0.004787143785506487f, 0.0067632077261805534f, 0.0073974765837192535f, 0.00849017035216093f, 0.003737150691449642f, 0.011445760726928711f, 0.007583275903016329f, 0.014871107414364815f, 0.009532904252409935f, 0.008300147950649261f, 0.00620604632422328f, 0.007892600260674953f, 0.006666284520179033f, 0.007272996474057436f, 0.004252315033227205f, 0.006299179513007402f, 0.008999536745250225f, 0.006267075892537832f, 0.0065347980707883835f, 0.007640236057341099f, 0.006421154830604792f, 0.007382377982139587f, 0.007037728559225798f, 0.00793984904885292f, 0.004054335877299309f, 0.006936928257346153f, 0.013942317105829716f, 0.0035672562662512064f, 0.012556386180222034f, 0.007491698954254389f, 0.007847641594707966f, 0.012146702036261559f, 0.013219484128057957f, 0.000104466438642703f, 0.013558788225054741f, 0.006647873669862747f, 0.007349055726081133f, 0.006703639402985573f, 0.008740700781345367f, 0.005632573273032904f, 0.003637563204392791f, 0.0071715968661010265f, 0.008992821909487247f, 0.005968739744275808f, 0.00866167526692152f, 0.009812195785343647f, 0.012791511602699757f, 0.00860146339982748f, 0.009007190354168415f, 0.005756310652941465f, 0.0108861168846488f, 0.005830719135701656f, 0.010705064050853252f, 0.009354833513498306f, 0.012724938802421093f, 1.9075952877756208e-05f, 0.008440214209258556f, 0.010641885921359062f, 0.007347834296524525f, 0.006792106200009584f, 0.0037085963413119316f, 0.008801517076790333f, 0.009113065898418427f, 0.006633578334003687f, 0.006399576552212238f, 0.005633919965475798f, 0.006138955242931843f, 0.0038129433523863554f, 0.007439425215125084f, 0.007756787817925215f, 0.00724448449909687f, 0.009183833375573158f, 0.008234359323978424f, 0.008431033231317997f, 0.0070277489721775055f, 0.006636388599872589f, 0.009578606113791466f, 0.013255797326564789f, 0.006448781583458185f, 0.005301437806338072f, 0.0006434326060116291f, 0.007880346849560738f, 0.006845065858215094f, 0.012184313498437405f, 0.006444024387747049f, 0.006206936668604612f, 0.010304215364158154f, 0.008106809109449387f, 0.007355775684118271f, 0.003373382380232215f, 0.005860071163624525f, 0.006659904960542917f, 0.006297129672020674f, 0.010128968395292759f, 0.0007405579090118408f, 0.00865949410945177f, 0.013379925861954689f, 0.013104393146932125f, 0.006018178537487984f, 0.0036573316901922226f, 0.011478754691779613f, 0.009221029467880726f, 0.008869265206158161f, 0.009938881732523441f, 0.005944317672401667f, 0.007355597801506519f, 0.007954681292176247f, 0.008880707435309887f, 0.0072983927093446255f, 0.0077192815952003f, 0.010224646888673306f, 0.005308778490871191f, 0.007187343202531338f, 0.008118104189634323f, 0.003792855190113187f, 0.0049038054421544075f, 0.004650672432035208f, 0.007287696935236454f, 0.00957863312214613f, 0.00040901792817749083f, 0.006346198730170727f, 0.011412423104047775f, 0.008814116939902306f, 0.007063793949782848f, 0.008613700978457928f, 0.007496540434658527f, 0.007468953263014555f, 0.008126532658934593f, 0.01373358629643917f, 0.00943982694298029f, 0.008669697679579258f, 0.010606066323816776f, 0.0059869736433029175f, 0.009102918207645416f, 0.010649989359080791f, 0.0065453797578811646f, 0.00754621671512723f, 0.009794093668460846f, 0.009915639646351337f, 0.0014213110553100705f, 0.008824339136481285f, 0.008733175694942474f, 0.0057977051474153996f, 0.00961441732943058f, 0.010514539666473866f, 0.007809055969119072f, 0.006570090539753437f, 0.00793798454105854f, 0.009598515927791595f, 0.008342782035470009f, 0.006947204004973173f, 0.010760799050331116f, 0.0035835313610732555f, 0.007342532742768526f, 0.007131008896976709f, 0.009980903007090092f, 0.009091444313526154f, 0.008358481340110302f, 0.009704473428428173f, 0.004828912205994129f, 0.007245521992444992f, 0.008644536137580872f, 0.009137146174907684f, 0.0059040202759206295f, 0.00988512672483921f, 0.003564051352441311f, 0.011859039776027203f, 0.006128661334514618f, 0.0003721325483638793f, 0.0077037992887198925f, 0.005677398759871721f, 0.010318053886294365f, 0.004614886362105608f, 0.008380613289773464f, 0.008642902597784996f, 4.3699965317500755e-05f, 0.010804597288370132f, 0.013135218061506748f, 0.006632526870816946f, 0.0033575536217540503f, 0.012421397492289543f, 0.010993764735758305f, 0.014605307020246983f, 0.008516021072864532f, 0.006396715994924307f, 0.008320639841258526f, 0.00723368301987648f, 0.012930705212056637f, 0.008509322069585323f, 0.006800978910177946f, 0.00522605050355196f, 0.009515784680843353f, 0.007336276583373547f, 0.01185445487499237f, 0.007177076302468777f, 0.008690256625413895f, 0.00813193991780281f, 0.004491214174777269f, 0.006480702664703131f, 0.009668083861470222f, 0.008739964105188847f, 0.00776651268824935f, 0.016649985685944557f, 0.0055454387329518795f, 0.008355559781193733f, 0.006630691234022379f, 0.005975165870040655f, 0.005774036981165409f, 0.005127761047333479f, 0.008005711250007153f, 0.0008536065579392016f, 0.01103933434933424f, 0.008067135699093342f, 0.009658001363277435f, 0.013263202272355556f, 0.004597772378474474f, 0.010087807662785053f, 0.00901650357991457f, 0.009323627687990665f, 0.009510844945907593f, 0.008498908951878548f, 0.010579094290733337f, 0.011235314421355724f, 0.013168321922421455f, 0.006225349381566048f, 0.008332040160894394f, 0.008243320509791374f, 0.012101714499294758f, 0.009054366499185562f, 0.0068972851149737835f, 0.0011454264167696238f, 0.010027457028627396f, 0.012913851998746395f, 0.00469155004248023f, 0.008043370209634304f, 0.0070678615011274815f, 0.006619015708565712f, 0.009033691138029099f, 0.007178419269621372f, 0.00862831063568592f, 0.00871358159929514f, 0.011511093005537987f, 0.004009823780506849f, 0.008598627522587776f, 0.01067301444709301f, 0.008814076893031597f, 0.0014832927845418453f, 0.01162290945649147f, 0.00031327910255640745f, 0.007140178233385086f, 0.007655708584934473f, 0.007904017344117165f, 0.011216172948479652f, 0.010523159988224506f, 0.012442254461348057f, 0.005646830890327692f, 0.0109406104311347f, 0.004842438269406557f, 0.004766698926687241f, 0.007769454270601273f, 0.007658013608306646f, 0.007218473590910435f, 0.005100549664348364f, 0.00789418164640665f, 0.013379919342696667f, 0.010010877624154091f, 0.009836082346737385f, 0.008358834311366081f, 0.010000566951930523f, 0.012669704854488373f, 0.005413963925093412f, 0.0047859977930784225f, 0.005798886064440012f, 2.906318877649028e-05f, 0.010590624995529652f, 0.0047837477177381516f, 0.005970253609120846f, 0.00677960691973567f, 0.007552613969892263f, 0.010772190056741238f, 0.007255044765770435f, 0.009122735820710659f, 0.0066022686660289764f, 0.00762692978605628f, 0.005686217453330755f, 0.008444036357104778f, 0.010839615017175674f, 0.005816725082695484f, 0.007037938106805086f, 0.006181320175528526f, 0.006466903258115053f, 0.009607170708477497f, 0.012252514250576496f, 0.006910800468176603f, 0.004718462470918894f, 0.008548002690076828f, 0.008646436035633087f, 0.0070132608525455f, 0.007417621556669474f, 0.011906296014785767f, 0.009940453805029392f, 0.009790629148483276f, 0.00782083161175251f, 0.009488141164183617f, 0.00990032684057951f, 0.009516758844256401f, 0.0068022035993635654f, 0.00515752611681819f, 0.006064001005142927f, 0.010289465077221394f, 0.00937669724225998f, 0.006871466524899006f, 7.898380135884508e-05f, 0.004211662337183952f, 0.005989139899611473f, 0.009469682350754738f, 0.011105003766715527f, 0.008888091892004013f, 0.0038754430133849382f, 0.008842707611620426f, 0.00159160397015512f, 0.009025710634887218f, 0.009060217998921871f, 0.004189287777990103f, 3.866668703267351e-05f, 0.010783099569380283f, 0.007633960340172052f, 0.008662095293402672f, 0.00453333230689168f, 0.012903084978461266f, 0.007407940924167633f, 0.00886610895395279f, 0.011360724456608295f, 0.010403825901448727f, 0.007614135276526213f, 0.0034835643600672483f, 0.007295429706573486f, 0.008638458326458931f, 0.012235783040523529f, 0.0006691563758067787f, 0.012674563564360142f, 0.0056229946203529835f, 0.006129284854978323f, 0.014105359092354774f, 0.00828874297440052f, 0.010018860921263695f, 0.005890920292586088f, 0.006864327006042004f, 0.009902670048177242f, 0.016282806172966957f, 0.005538850091397762f, 0.005167079623788595f, 0.00615844689309597f, 0.0071403649635612965f, 0.0070859589613974094f, 0.007412192411720753f, 0.019878311082720757f, 0.0050819492898881435f, 0.0077356984838843346f, 0.00625296775251627f, 0.010668572038412094f, 0.0038636273238807917f, 0.008309142664074898f, 0.008515202440321445f, 0.010424798354506493f, 0.008596046827733517f, 0.01089115533977747f, 0.0062187123112380505f, 0.007155525032430887f, 0.0069803958758711815f, 0.01078017521649599f, 0.006750838365405798f, 0.007240138947963715f, 0.006079335231333971f, 0.004013800993561745f, 0.00602616835385561f, 0.006726510357111692f, 0.00846437644213438f, 0.010236880742013454f, 0.009471521712839603f, 0.021790577098727226f, 0.004023750778287649f, 0.007349593564867973f, 0.008199227973818779f, 0.016102563589811325f, 0.008829290978610516f, 0.004327557049691677f, 0.003373033832758665f, 0.007071259897202253f, 0.007832717150449753f, 0.0063515533693134785f, 0.007476025726646185f, 0.005082791671156883f, 0.006060269195586443f, 0.01542037446051836f, 0.015375422313809395f, 0.008026158437132835f, 0.008275074884295464f, 0.007353668101131916f, 0.007139228284358978f, 0.005534877069294453f, 0.004393915645778179f, 0.006672669667750597f, 0.01113552413880825f, 0.007328517735004425f, 0.00828549638390541f, 0.00618001027032733f, 0.008132480084896088f, 0.007168326526880264f, 0.010682822205126286f, 0.0036728577688336372f, 0.006942532490938902f, 0.0121373375877738f, 0.005973939783871174f, 0.0030050030909478664f, 0.009393543936312199f, 0.008461791090667248f, 0.01228596642613411f, 0.008327522315084934f, 0.007812092546373606f, 0.004104933701455593f, 0.009585696272552013f, 0.008780727162957191f, 0.009943331591784954f, 0.00900676753371954f, 0.00589708611369133f, 0.007503119762986898f, 0.009378848597407341f, 0.0028435667045414448f, 0.006980378646403551f, 0.010563005693256855f, 0.0036532531958073378f, 0.006184941157698631f, 0.003813637187704444f, 0.0001484548265580088f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #102 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_87_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.01275310106575489f),
    AI_PACK_INTQ_ZP(16)))

/* Int quant #103 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_87_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 105,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005423756781965494f, 0.004468212835490704f, 0.005364867392927408f, 0.004751989152282476f, 0.005746953655034304f, 0.004574775230139494f, 0.005482540000230074f, 0.006051873788237572f, 0.005455404054373503f, 0.004923718050122261f, 0.0057215155102312565f, 0.007923969067633152f, 0.006603513844311237f, 0.005365422461181879f, 0.0050688693299889565f, 0.005773436743766069f, 0.004776766523718834f, 0.006117032840847969f, 0.006104684434831142f, 0.0039894296787679195f, 0.005200860556215048f, 0.005230372305959463f, 0.005388176068663597f, 0.0053453207947313786f, 0.005100438836961985f, 0.007211117539554834f, 0.005316566210240126f, 0.005571192130446434f, 0.005647154524922371f, 0.006828720215708017f, 0.005920137744396925f, 0.006669440306723118f, 0.005777393002063036f, 0.006746694911271334f, 0.006438012700527906f, 0.006054267752915621f, 0.005463124252855778f, 0.005717370193451643f, 0.008634131401777267f, 0.0055436035618186f, 0.006548350211232901f, 0.005945776589214802f, 0.006521877832710743f, 0.005870564840734005f, 0.005887040868401527f, 0.004959647543728352f, 0.005847935564815998f, 0.004752918612211943f, 0.005759608931839466f, 0.006221766583621502f, 0.005411248654127121f, 0.00614243745803833f, 0.006725184619426727f, 0.005776305217295885f, 0.006369071081280708f, 0.00542967114597559f, 0.006780180614441633f, 0.007725127041339874f, 0.005180443171411753f, 0.009341847151517868f, 0.007619057781994343f, 0.006820976734161377f, 0.006418755277991295f, 0.006306519266217947f, 0.007275148760527372f, 0.007018079981207848f, 0.005995168350636959f, 0.0049508800730109215f, 0.006365032866597176f, 0.005833473987877369f, 0.0066971806809306145f, 0.005355439614504576f, 0.006634359247982502f, 0.006179790943861008f, 0.005779136437922716f, 0.005395589396357536f, 0.0073572187684476376f, 0.006661302875727415f, 0.005028797313570976f, 0.005824131425470114f, 0.005434386897832155f, 0.006047549657523632f, 0.007231180556118488f, 0.00549686374142766f, 0.006049402989447117f, 0.005655842367559671f, 0.006504550110548735f, 0.006333138793706894f, 0.0051688868552446365f, 0.005688172299414873f, 0.006098208483308554f, 0.005857408046722412f, 0.007239926606416702f, 0.005192208103835583f, 0.006564628332853317f, 0.005247987806797028f, 0.006210817489773035f, 0.0068413917906582355f, 0.005380137823522091f, 0.007760762237012386f, 0.006709078326821327f, 0.005010750610381365f, 0.005603629630059004f, 0.005859192926436663f, 0.006731587462127209f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #104 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_89_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.019810957834124565f),
    AI_PACK_INTQ_ZP(-24)))

/* Int quant #105 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_89_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 630,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.001228742185048759f, 0.0015470092184841633f, 0.00127891032025218f, 0.001279245363548398f, 0.0010531223379075527f, 0.0012348979944363236f, 0.0003125585790257901f, 0.0010157590731978416f, 0.0007841815240681171f, 0.0011929386528208852f, 0.00153634964954108f, 0.0015333305345848203f, 0.0013780741719529033f, 0.0015671153087168932f, 0.00015493233513552696f, 0.0013267286121845245f, 0.0011739892652258277f, 0.00035454402677714825f, 0.0014087193412706256f, 0.001235385425388813f, 0.0011242503533139825f, 0.0011801021173596382f, 0.0010729334317147732f, 0.0013246891321614385f, 0.0007672946085222065f, 0.0013093907618895173f, 0.0013284253655001521f, 0.001338196569122374f, 0.0010459600016474724f, 0.0012852066429331899f, 0.001993444748222828f, 0.001094371429644525f, 0.0015214087907224894f, 0.00011557976540643722f, 0.0006593818543478847f, 0.00136780203320086f, 0.0014097760431468487f, 0.001098925480619073f, 0.0011583552695810795f, 0.001076865242794156f, 0.0012486432678997517f, 0.001253108261153102f, 0.0018657963955774903f, 0.0012002552393823862f, 0.001736392267048359f, 0.0010368840303272009f, 0.0014113414799794555f, 0.0012305662967264652f, 0.001689764205366373f, 0.0011445757700130343f, 0.0005687631783075631f, 0.001322124619036913f, 0.0015011787181720138f, 0.0010036358144134283f, 0.001190964481793344f, 0.0012241292279213667f, 0.001190884388051927f, 0.0015368555905297399f, 0.0012255789479240775f, 0.0012659841449931264f, 0.0011770223500207067f, 0.0012867969926446676f, 0.0008913823985494673f, 0.0009231402073055506f, 0.00018280789663549513f, 0.00011946885933866724f, 0.0011970544001087546f, 0.0017884824192151427f, 0.0018234595190733671f, 0.0012986260699108243f, 0.0011458839289844036f, 0.001009036204777658f, 0.0015768689336255193f, 0.0008075576624833047f, 0.0010336022824048996f, 0.0011349095730111003f, 0.001167414360679686f, 0.0014072608901187778f, 0.0013242949498817325f, 0.0021213246509432793f, 0.00010238076356472448f, 0.001517598982900381f, 0.0006246783887036145f, 0.0011626643827185035f, 0.0002496694796718657f, 0.0010831975378096104f, 0.0014827526174485683f, 0.00010852825653273612f, 0.00020990152552258223f, 0.0012798793613910675f, 0.0014643693575635552f, 0.001466497778892517f, 0.0014584322925657034f, 0.000701405166182667f, 0.0017540572443976998f, 0.001135878381319344f, 0.0009634695597924292f, 0.0006353390053845942f, 0.00021346080757211894f, 0.0007029215921647847f, 0.0010310574434697628f, 0.0012449083151295781f, 0.0011729304678738117f, 0.0015637525357306004f, 0.00142978026997298f, 0.0004469435370992869f, 0.0014474939089268446f, 0.00021736747294198722f, 0.001015293295495212f, 0.0016431958647444844f, 0.0016063706716522574f, 0.0013750074431300163f, 0.0014088682364672422f, 0.0015077480347827077f, 0.0013783348258584738f, 0.001007302780635655f, 0.0015015567187219858f, 0.00163623271510005f, 0.0015642732614651322f, 0.0011701517505571246f, 0.0007163211703300476f, 0.0008936692029237747f, 0.0008387202396988869f, 0.0016804798506200314f, 0.0012925064656883478f, 0.0012661657528951764f, 0.0011042322730645537f, 0.001790498266927898f, 0.0009199011838063598f, 0.0008778696646913886f, 0.000980291166342795f, 0.0013569038128480315f, 0.001069987891241908f, 0.0010629179887473583f, 0.0013447048841044307f, 0.0013042115606367588f, 0.0012364494614303112f, 0.001290099578909576f, 0.000266252551227808f, 0.0011123972944915295f, 0.001262861886061728f, 0.0013978388160467148f, 0.0011205119080841541f, 0.0009898887947201729f, 0.00042299579945392907f, 0.0013798200525343418f, 0.0008766675600782037f, 0.0011593885719776154f, 0.0016112240264192224f, 0.0011175316758453846f, 0.001324404263868928f, 0.0011494794161990285f, 0.0011113190557807684f, 0.0010962418746203184f, 0.0013389899395406246f, 0.0012599078472703695f, 0.001451214891858399f, 0.0001520418154541403f, 0.0015620766207575798f, 0.0008923684363253415f, 0.001264695543795824f, 0.001163001754321158f, 0.0012403783621266484f, 0.0006630158168263733f, 0.0013266407186165452f, 0.0009428900666534901f, 0.0012927362695336342f, 0.00016139655781444162f, 0.0012899496359750628f, 0.0008190086809918284f, 0.001374966697767377f, 0.00017744889191817492f, 0.001483753090724349f, 0.0013786968775093555f, 0.001050301711075008f, 0.000998502247966826f, 0.0016603806288912892f, 0.0016216912772506475f, 0.0005424119299277663f, 0.0010009745601564646f, 0.0008990095811896026f, 0.0010027200914919376f, 0.001453641802072525f, 0.0014535797527059913f, 0.00132431008387357f, 0.0013025779044255614f, 0.0011778253829106688f, 0.0012538317823782563f, 0.001405940973199904f, 0.0015257569029927254f, 0.0014358273474499583f, 8.565407915739343e-05f, 0.0010445377556607127f, 0.0006671033333986998f, 0.0015206881798803806f, 0.00121625408064574f, 0.0010685547022148967f, 0.00148877187166363f, 0.0011949387844651937f, 0.0001668741024332121f, 0.00079391646431759f, 0.0011107526952400804f, 0.0009140734910033643f, 0.0016201356193050742f, 0.0013279970735311508f, 0.0020000427030026913f, 0.001635194756090641f, 0.0009998595342040062f, 0.0012990111717954278f, 0.0012605447554960847f, 0.0017432619351893663f, 0.00022056043962948024f, 0.0015648656990379095f, 0.0012427862966433167f, 0.0011991143692284822f, 0.0009299091761931777f, 0.001352327293716371f, 0.0009987418306991458f, 0.0008813691674731672f, 0.0009892962407320738f, 0.0011490178294479847f, 0.001388027099892497f, 0.0010261844145134091f, 0.0009347305749543011f, 0.0013281251303851604f, 0.0010382295586168766f, 0.0016466944944113493f, 0.0013385199708864093f, 0.0009707438293844461f, 0.0014014365151524544f, 0.0008967165485955775f, 0.001197401317767799f, 0.0006296868086792529f, 0.00016755922115407884f, 0.0007095630862750113f, 0.0004526402335613966f, 0.001028329017572105f, 0.0012470840010792017f, 0.0013856657315045595f, 0.0011194123653694987f, 0.0016559803625568748f, 0.001199581427499652f, 0.0016945378156378865f, 0.0010800774907693267f, 0.00042162195313721895f, 0.0014029223239049315f, 0.0013240543194115162f, 0.0011162090813741088f, 0.00029934264603070915f, 0.0012868604389950633f, 0.0017474018968641758f, 0.0015922359889373183f, 0.001462488085962832f, 0.001093363156542182f, 0.00032366361119784415f, 0.0010073913726955652f, 0.0013933159643784165f, 0.00013400953321252018f, 0.0015459181740880013f, 0.0006662087980657816f, 0.0011225332273170352f, 0.0011390961008146405f, 0.0002735728630796075f, 0.0010344844777137041f, 0.0011557549005374312f, 0.001495806616730988f, 0.0014421280939131975f, 0.0012728105066344142f, 0.0012133605778217316f, 0.001033578417263925f, 0.0001603345008334145f, 0.0012865504249930382f, 0.0011161380680277944f, 0.001101435860618949f, 0.0015169883845373988f, 0.0012904958566650748f, 0.0011285626096650958f, 0.0011228701332584023f, 0.000726104190107435f, 0.0013619475066661835f, 0.0001693100348347798f, 0.0013737974222749472f, 0.0015256482874974608f, 0.0012911638477817178f, 0.001274977927096188f, 0.0017123715952038765f, 7.943722448544577e-05f, 0.000255731021752581f, 0.0012841438874602318f, 0.001236720010638237f, 0.0005904801655560732f, 0.0013831190299242735f, 0.00010571122402325273f, 0.00016735751705709845f, 0.0014767152024433017f, 0.0011924506397917867f, 0.0015487944474443793f, 0.0014222444733604789f, 0.0014243160840123892f, 0.0012079211883246899f, 0.0005621107993647456f, 0.0013832554686814547f, 0.0006147304666228592f, 0.0011606214102357626f, 0.0013027285458520055f, 0.001139012980274856f, 0.0015452023362740874f, 0.001113929902203381f, 0.0011682492913678288f, 0.001900586998090148f, 0.0010507197584956884f, 0.0015797170344740152f, 0.0011830871226266026f, 0.0016902004135772586f, 0.0021037596743553877f, 0.0019333205418661237f, 0.0015760911628603935f, 0.0012076415587216616f, 0.0005295207374729216f, 0.0010007914388552308f, 0.0010872108396142721f, 0.0013991852756589651f, 0.0014901857357472181f, 0.0011434742482379079f, 0.0015274647157639265f, 0.0011009307345375419f, 0.0015177008463069797f, 0.001032137544825673f, 0.00026405692915432155f, 0.0016807811334729195f, 0.0015793431084603071f, 0.0009723579860292375f, 0.0012637657346203923f, 0.001054190332069993f, 0.0013677477836608887f, 0.0020039770752191544f, 0.0011474922066554427f, 0.0017431859159842134f, 0.0009873659582808614f, 0.0016259381081908941f, 0.0013094288296997547f, 0.001116083818487823f, 0.0012920808512717485f, 0.0009560491307638586f, 0.0013055355520918965f, 0.001480818260461092f, 0.0012229362037032843f, 0.0015936769777908921f, 0.001261491677723825f, 0.001543109305202961f, 0.001220444799400866f, 0.001603422686457634f, 0.0012469396460801363f, 0.0011164795141667128f, 0.00136518944054842f, 0.00019478909962344915f, 0.0014206095365807414f, 0.0013071770081296563f, 0.0013492908328771591f, 0.0016327841440215707f, 0.0011300063924863935f, 0.000145803700434044f, 0.0011502626584842801f, 0.0017752298153936863f, 0.0011645444901660085f, 0.0017322247149422765f, 0.0013480407651513815f, 0.0015516408020630479f, 0.0012012077495455742f, 0.0012835804373025894f, 0.0010749639477580786f, 0.0013126906706020236f, 0.0015529276570305228f, 0.0012368601746857166f, 0.00012824255099985749f, 0.00018798215023707598f, 0.0012643950758501887f, 0.0014586172765120864f, 0.0011738797184079885f, 0.0011332964058965445f, 0.0012601562775671482f, 0.0013771747471764684f, 0.001879742369055748f, 0.0007823376217857003f, 0.0012717278441414237f, 0.0009206209797412157f, 0.001127523137256503f, 0.0014707845402881503f, 0.0016092590522021055f, 0.0006886521587148309f, 0.0017933585913851857f, 0.0016742181032896042f, 0.0013862031046301126f, 0.0016293555963784456f, 0.001108806929551065f, 0.0010017894674092531f, 0.0013203086564317346f, 0.00017974346701521426f, 0.001067980658262968f, 0.001192257972434163f, 0.00163279811386019f, 0.0001350598322460428f, 0.001001836033537984f, 0.00018378366075921804f, 0.0014053271152079105f, 0.0013080377830192447f, 0.0015410407213494182f, 0.0011236679274588823f, 0.00033798121148720384f, 0.0010452641872689128f, 0.0009602825157344341f, 0.0012003328884020448f, 0.0016043403884395957f, 0.0017799922497943044f, 0.0010861009359359741f, 0.001468332251533866f, 0.0016327968332916498f, 0.0011536652455106378f, 0.00026174672530032694f, 0.001024586264975369f, 0.0016311353538185358f, 0.0011402058880776167f, 0.0009115849388763309f, 9.284591942559928e-05f, 0.0009996623266488314f, 0.0013097935589030385f, 0.0010446967789903283f, 0.0011819519568234682f, 0.00125386961735785f, 0.0009399421978741884f, 0.0009386285091750324f, 0.000999455340206623f, 0.0016913233557716012f, 0.0015022311126813293f, 0.0009822417050600052f, 0.001254706410691142f, 0.0018797563388943672f, 0.0001800694444682449f, 0.0010859945323318243f, 0.001248206477612257f, 0.0011377768823876977f, 0.0011981570860370994f, 0.0015899194404482841f, 0.0015830716583877802f, 0.0010851614642888308f, 0.0012233398156240582f, 0.0013537765480577946f, 0.000665143656078726f, 0.0012712491443380713f, 0.0009131282567977905f, 0.001154446741566062f, 0.0010862072231248021f, 0.0007604554994031787f, 0.0001876937603810802f, 0.00018322891264688224f, 0.0004118511569686234f, 0.0017336078453809023f, 0.001555245602503419f, 0.0016446697991341352f, 0.0012182992650195956f, 0.0011634720722213387f, 0.0002223008923465386f, 0.0014349606353789568f, 0.000985810300335288f, 0.00016923756629694253f, 0.00036162007017992437f, 0.0013036748860031366f, 0.0015399276744574308f, 0.0009949434315785766f, 0.0011944647412747145f, 0.0015582183841615915f, 0.001212945906445384f, 0.001481176121160388f, 0.0016652196645736694f, 0.00036891087074764073f, 0.0012892214581370354f, 0.001256404328159988f, 0.0011003981344401836f, 0.0014434773474931717f, 0.0012640280183404684f, 0.001002791104838252f, 0.0010226108133792877f, 0.0013414989225566387f, 0.0013134147739037871f, 0.0014658402651548386f, 0.0015001604333519936f, 0.0014046618016436696f, 0.0014379041967913508f, 0.0012457772390916944f, 0.0011754854349419475f, 0.0005986032192595303f, 0.0008064942667260766f, 0.001560583128593862f, 0.001347393379546702f, 0.0013327129418030381f, 0.0011573510710150003f, 0.0015970066888257861f, 0.0011916812509298325f, 0.0013896485324949026f, 0.0009862591978162527f, 0.0007142348331399262f, 0.0015419777482748032f, 0.001334689324721694f, 0.001815290655940771f, 0.00017362803919240832f, 0.0011322923237457871f, 0.001217178418301046f, 0.0009334772475995123f, 0.0012994277058169246f, 0.0010906419483944774f, 0.001375408610329032f, 0.0010751994559541345f, 0.0012121505569666624f, 0.0013527184491977096f, 0.0015675310278311372f, 0.0011979583650827408f, 0.0011439606314525008f, 0.0009943974437192082f, 0.0008592871599830687f, 0.001228771056048572f, 0.0014949241885915399f, 0.0009040434379130602f, 0.000977106625214219f, 0.0009350611362606287f, 0.0014242819743230939f, 0.0005150686483830214f, 0.0001605143625056371f, 0.001486152526922524f, 0.000865807116497308f, 0.0020596743561327457f, 0.0015595421427860856f, 0.00017938837117981166f, 0.0016262698918581009f, 0.0013912601862102747f, 0.001302394550293684f, 0.001558696269057691f, 0.0011673957342281938f, 0.001708197989501059f, 0.0016267196042463183f, 0.0012977386359125376f, 0.0008436752250418067f, 0.00029561115661635995f, 0.0011383944656699896f, 0.0012366665760055184f, 0.0009121558978222311f, 0.001264831516891718f, 0.000807248055934906f, 0.0010514667956158519f, 0.001626078155823052f, 0.0014009290607646108f, 0.0012589748948812485f, 0.0019977439660578966f, 0.00015281526430044323f, 7.722290320089087e-05f, 0.0009669701685197651f, 0.0012573685962706804f, 0.0010525226825848222f, 0.0011443935800343752f, 0.00021459520212374628f, 0.0007370106177404523f, 0.001230024266988039f, 0.002390075009316206f, 0.0015399581752717495f, 0.00023398750636260957f, 0.00016102835070341825f, 0.0009358625393360853f, 0.0008787866099737585f, 0.0011600094148889184f, 0.0009169144323095679f, 0.0014545154990628362f, 0.0008906574221327901f, 0.0011372416047379375f, 0.0010612274054437876f, 0.0022064826916903257f, 0.0014570261118933558f, 8.913574129110202e-05f, 0.0009558149031363428f, 0.0009460094152018428f, 0.0014858273789286613f, 0.0022222851403057575f, 0.0011277614394202828f, 0.0011041898978874087f, 0.0015479418216273189f, 0.0014709241222590208f, 0.0017339737387374043f, 0.00016693994984962046f, 0.0011984173906967044f, 0.0014781790086999536f, 0.0011965838493779302f, 0.00067276501795277f, 0.0008755729650147259f, 0.0012329777237027884f, 0.0013727890327572823f, 0.0012239250354468822f, 0.0006660577491857111f, 0.0010712603107094765f, 0.0011449384037405252f, 7.427849050145596e-05f, 0.001109659904614091f, 0.000983624835498631f, 0.0010519431671127677f, 0.0013299809070304036f, 0.0014399077044799924f, 0.0010854981373995543f, 0.0002280341723235324f, 0.0010843225754797459f, 0.000700230710208416f, 0.0013069200795143843f, 0.0010184072889387608f, 0.0011495639337226748f, 0.0010626177536323667f, 0.00065228232415393f, 0.0013791697565466166f, 0.001433673081919551f, 0.0011195209808647633f, 0.0013091207947582006f, 0.0010382805485278368f, 0.0009076858405023813f, 0.0011516563827171922f, 0.0010551434243097901f, 0.0022128154523670673f, 0.0014680431922897696f, 0.001167312846519053f, 0.0014297161251306534f, 0.0017414954490959644f, 0.0013113049790263176f, 0.0013816545251756907f, 0.0001486647961428389f, 0.0011252776021137834f, 0.0012385852169245481f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #106 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_8_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.011256320402026176f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #107 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_8_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004616585560142994f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #108 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_8_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 21,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.01970645599067211f, 0.024613143876194954f, 0.02107662335038185f, 0.012692512013018131f, 0.02683110721409321f, 0.041064564138650894f, 0.026224523782730103f, 0.016298601403832436f, 0.02755407616496086f, 0.012568285688757896f, 0.02416118048131466f, 0.017529595643281937f, 0.012983298860490322f, 0.026369385421276093f, 0.016571421176195145f, 0.015500138513743877f, 0.017872903496026993f, 0.022987985983490944f, 0.019733354449272156f, 0.01928042434155941f, 0.04487255588173866f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #109 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_92_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005406513810157776f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #110 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_92_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0023506737779825926f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #111 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_92_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 630,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.008380523882806301f, 0.004844903014600277f, 0.009953789412975311f, 0.008921721018850803f, 0.006234837230294943f, 0.0077968258410692215f, 0.009727911092340946f, 0.006709287408739328f, 0.010446225292980671f, 0.009205884300172329f, 0.004817514680325985f, 0.011247439309954643f, 0.008005427196621895f, 0.005228419788181782f, 0.00754242530092597f, 0.007224333472549915f, 0.007326433435082436f, 0.006485165096819401f, 0.0034603544045239687f, 0.007528591435402632f, 0.010038504377007484f, 0.007865289226174355f, 0.007004386745393276f, 0.009406784549355507f, 0.00651062885299325f, 0.007373873144388199f, 0.01100466400384903f, 0.006874289829283953f, 0.007592986803501844f, 0.005307361949235201f, 0.003973577171564102f, 0.007148372940719128f, 0.006354703567922115f, 0.005200926214456558f, 0.0028652618639171124f, 0.007000352256000042f, 0.007985924370586872f, 0.007983194664120674f, 0.005091228988021612f, 0.010390805080533028f, 0.007088223937898874f, 0.008172324858605862f, 0.006969729904085398f, 0.007206689100712538f, 0.007280072662979364f, 0.012284601107239723f, 0.011872942559421062f, 0.008083987981081009f, 0.007965880446135998f, 0.009778950363397598f, 0.004350972827523947f, 0.015095650218427181f, 0.0028250901959836483f, 0.007751062978059053f, 0.0069871447049081326f, 0.00994838960468769f, 0.00755451200529933f, 0.003403118345886469f, 0.009568472392857075f, 0.010036108084022999f, 0.0048670694231987f, 0.0065012406557798386f, 0.014225805178284645f, 0.008083796128630638f, 0.007191124837845564f, 0.0033151793759316206f, 0.01107852254062891f, 0.008348089642822742f, 0.00269089313223958f, 0.007105384487658739f, 0.0077229212038218975f, 0.010077383369207382f, 0.009533131495118141f, 0.0051611606031656265f, 0.007748836185783148f, 0.007462068926542997f, 0.008106311783194542f, 0.007049345877021551f, 0.005541478283703327f, 0.007753728423267603f, 0.002119308803230524f, 0.010079143568873405f, 0.007686966098845005f, 0.003699626075103879f, 0.00612251553684473f, 0.007514673285186291f, 0.005863948259502649f, 0.0009835913078859448f, 0.007269440684467554f, 0.009047762490808964f, 0.009076186455786228f, 0.008174161426723003f, 0.008060977794229984f, 0.008152036927640438f, 0.009147601202130318f, 0.005999981891363859f, 0.0077158608473837376f, 0.0030780595261603594f, 0.007204450201243162f, 0.011202436871826649f, 0.007604080252349377f, 0.008319106884300709f, 0.006669783033430576f, 0.011586863547563553f, 0.008940532803535461f, 0.002808882389217615f, 0.0052801170386374f, 0.014042748138308525f, 0.00588681735098362f, 0.003917543683201075f, 0.008110915310680866f, 0.008485067635774612f, 0.006532248109579086f, 0.007635354995727539f, 0.007552805356681347f, 0.0069318185560405254f, 0.005395438522100449f, 0.009922907687723637f, 0.004326618742197752f, 0.005169615615159273f, 0.0039766826666891575f, 0.007505116518586874f, 0.00584067590534687f, 0.008120731450617313f, 0.008376921527087688f, 0.008229791186749935f, 0.004264884628355503f, 0.007577683310955763f, 0.002945543034002185f, 0.006055481731891632f, 0.006565563380718231f, 0.005514325108379126f, 0.0073769851587712765f, 0.007987773977220058f, 0.010683433152735233f, 0.007845506072044373f, 0.008024221286177635f, 0.008303356356918812f, 0.007251087110489607f, 0.011326807551085949f, 0.005087885539978743f, 0.005025127902626991f, 0.0078122178092598915f, 0.006867351476103067f, 0.016106415539979935f, 0.009802522137761116f, 0.006604344118386507f, 0.006941498257219791f, 0.009392241016030312f, 0.008971881121397018f, 0.007629546336829662f, 0.008965757675468922f, 0.010640219785273075f, 0.006769202183932066f, 0.0096359234303236f, 0.005388499703258276f, 0.008184164762496948f, 0.0031509806867688894f, 0.008660889230668545f, 0.003609687089920044f, 0.004936213605105877f, 0.007371441461145878f, 0.007548814173787832f, 0.006760039366781712f, 0.006552730221301317f, 0.007204429246485233f, 0.010777131654322147f, 0.003884742269292474f, 0.0040275766514241695f, 0.007162916008383036f, 0.0067992000840604305f, 0.003984412644058466f, 0.005675712134689093f, 0.009190114215016365f, 0.00992706697434187f, 0.007512412965297699f, 0.010052656754851341f, 0.007689107209444046f, 0.0030327532440423965f, 0.003681610571220517f, 0.003506386885419488f, 0.01361319050192833f, 0.005755018442869186f, 0.00617211265489459f, 0.003534086514264345f, 0.006605399772524834f, 0.010361290536820889f, 0.008254813961684704f, 0.008647843264043331f, 0.006723052356392145f, 0.008569146506488323f, 0.0009497415740042925f, 0.002925438806414604f, 0.005851318594068289f, 0.0030721123330295086f, 0.0062837447039783f, 0.006229097489267588f, 0.0069611286744475365f, 0.008042433299124241f, 0.004909355193376541f, 0.006170469336211681f, 0.006630451884120703f, 0.004356073681265116f, 0.009094548411667347f, 0.011589969508349895f, 0.007358325179666281f, 0.008295541629195213f, 0.004254328086972237f, 0.010738668031990528f, 0.006882776506245136f, 0.017360800877213478f, 0.007891972549259663f, 0.009106908924877644f, 0.0065518771298229694f, 0.010060098022222519f, 0.00577852688729763f, 0.01262165978550911f, 0.0037151591386646032f, 0.005794460419565439f, 0.007121297996491194f, 0.00872613862156868f, 0.002574056154116988f, 0.00646192068234086f, 0.011765873990952969f, 0.004448398947715759f, 0.008714079856872559f, 0.007419149857014418f, 0.00733067374676466f, 0.011072969995439053f, 0.008289356715977192f, 0.009071609005331993f, 0.0041143330745399f, 0.0039245327934622765f, 0.0006087911897338927f, 0.00304146995767951f, 0.020107481628656387f, 0.005737090017646551f, 0.009431565180420876f, 0.00698027852922678f, 0.005596817005425692f, 0.005476437974721193f, 0.0064378161914646626f, 0.00943415705114603f, 0.00755059951916337f, 0.0030960384756326675f, 0.007400390692055225f, 0.006517122965306044f, 0.003745232941582799f, 0.0057089244946837425f, 0.007686647120863199f, 0.01527226623147726f, 0.004264273215085268f, 0.008113346062600613f, 0.007483658846467733f, 0.013118220493197441f, 0.0069209798239171505f, 0.0089708948507905f, 0.001309447456151247f, 0.007737631909549236f, 0.003594084409996867f, 0.009761353954672813f, 0.007466231472790241f, 0.007912889122962952f, 0.006762410514056683f, 0.007839003577828407f, 0.003881624899804592f, 0.015130315907299519f, 0.005892983637750149f, 0.005891360808163881f, 0.006272056605666876f, 0.004725526552647352f, 0.004202940035611391f, 0.004126178566366434f, 0.008940709754824638f, 0.0072763836942613125f, 0.003521146485581994f, 0.0050841812044382095f, 0.007308995351195335f, 0.003277716226875782f, 0.010360153391957283f, 0.0018965204944834113f, 0.010538820177316666f, 0.008172187954187393f, 0.00730135990306735f, 0.00947784073650837f, 0.015587519854307175f, 0.001154123106971383f, 0.009516178630292416f, 0.007268749177455902f, 0.003710994031280279f, 0.0028245660942047834f, 0.0036363506224006414f, 0.0025413548573851585f, 0.004171182867139578f, 0.005618477240204811f, 0.006666747387498617f, 0.0038529555313289165f, 0.006711833644658327f, 0.01268021110445261f, 0.010000585578382015f, 0.012713603675365448f, 0.004246302414685488f, 0.005518898367881775f, 0.00569081399589777f, 0.009000820107758045f, 0.005876745097339153f, 0.010679214261472225f, 0.005669050849974155f, 0.00719096465036273f, 0.008041387423872948f, 0.008258115500211716f, 0.004512724932283163f, 0.007090562488883734f, 0.0027471818029880524f, 0.004099104553461075f, 0.003817932680249214f, 0.006928983610123396f, 0.01119750551879406f, 0.003944349475204945f, 0.010417691431939602f, 0.006004973314702511f, 0.007820121943950653f, 0.004552177619189024f, 0.009225279092788696f, 0.003616620786488056f, 0.007871388457715511f, 0.00709049915894866f, 0.006533199455589056f, 0.008916094899177551f, 0.007823598571121693f, 0.008132892660796642f, 0.008873600512742996f, 0.0076468149200081825f, 0.006467276718467474f, 0.005537581164389849f, 0.005008772946894169f, 0.004189635626971722f, 0.007844696752727032f, 0.007205743342638016f, 0.006834752392023802f, 0.006224180571734905f, 0.008746766485273838f, 0.008585643023252487f, 0.009231342934072018f, 0.007464135996997356f, 0.009257744066417217f, 0.010180586017668247f, 0.009066082537174225f, 0.009452159516513348f, 0.0040896194986999035f, 0.0070465849712491035f, 0.005580554250627756f, 0.0039825113490223885f, 0.00915422011166811f, 0.009145531803369522f, 0.004998787306249142f, 0.007034042850136757f, 0.006106084678322077f, 0.011962064541876316f, 0.008159911260008812f, 0.007567277178168297f, 0.004470206797122955f, 0.004802235402166843f, 0.007276030257344246f, 0.010181757621467113f, 0.005607377737760544f, 0.003936630208045244f, 0.009615249000489712f, 0.0048700859770178795f, 0.0037460981402546167f, 0.008299550041556358f, 0.006148970685899258f, 0.004263489507138729f, 0.005837562028318644f, 0.0014261488104239106f, 0.010462816804647446f, 0.007904577068984509f, 0.010221550241112709f, 0.008239425718784332f, 0.008112038485705853f, 0.007429780904203653f, 0.008898775093257427f, 0.006769686006009579f, 0.006471077911555767f, 0.004977910313755274f, 0.008201445452868938f, 0.009595283307135105f, 0.01551036536693573f, 0.010503025725483894f, 0.00840702559798956f, 0.009043898433446884f, 0.00888643879443407f, 0.003971941769123077f, 0.010394248180091381f, 0.0054918271489441395f, 0.007087202742695808f, 0.014263064600527287f, 0.015312261879444122f, 0.004478460177779198f, 0.008203347213566303f, 0.0069603389129042625f, 0.008320284076035023f, 0.006287124007940292f, 0.006136764772236347f, 0.005567862186580896f, 0.007025072816759348f, 0.010021079331636429f, 0.004150723107159138f, 0.009309967048466206f, 0.003675897140055895f, 0.0038789899554103613f, 0.005871437955647707f, 0.004914482589811087f, 0.009800389409065247f, 0.009392496198415756f, 0.004203054588288069f, 0.0065250336192548275f, 0.008333533070981503f, 0.008006074465811253f, 0.004704733844846487f, 0.005910687148571014f, 0.011721041984856129f, 0.008283121511340141f, 0.006329297553747892f, 0.011147044599056244f, 0.005017890129238367f, 0.012489303946495056f, 0.011948620900511742f, 0.00743218045681715f, 0.0085134981200099f, 0.007435972336679697f, 0.007237324491143227f, 0.008803904987871647f, 0.00716443033888936f, 0.005300232209265232f, 0.008648881688714027f, 0.009410717524588108f, 0.002100184094160795f, 0.007055777125060558f, 0.00921387504786253f, 0.004425310529768467f, 0.0050848075188696384f, 0.0096780089661479f, 0.007219749037176371f, 0.00701253954321146f, 0.009487662464380264f, 0.0033429982140660286f, 0.003322131698951125f, 0.006202359683811665f, 0.0054360018111765385f, 0.006246423814445734f, 0.00540674664080143f, 0.008798006922006607f, 0.0010043374495580792f, 0.01416188944131136f, 0.011162913404405117f, 0.006983503233641386f, 0.009907829575240612f, 0.009145397692918777f, 0.004073919262737036f, 0.009875275194644928f, 0.008250294253230095f, 0.008643120527267456f, 0.00849432498216629f, 0.00506303645670414f, 0.00810550432652235f, 0.011405314318835735f, 0.007765805348753929f, 0.0031342890579253435f, 0.00803002342581749f, 0.010350597091019154f, 0.006119034253060818f, 0.0118504473939538f, 0.0032993927597999573f, 0.0021800275426357985f, 0.007680228445678949f, 0.008283748291432858f, 0.008721963502466679f, 0.008471903391182423f, 0.005432847421616316f, 0.0036580869928002357f, 0.004425670951604843f, 0.006963263265788555f, 0.012297107838094234f, 0.005006778985261917f, 0.0044862194918096066f, 0.017253123223781586f, 0.007946197874844074f, 0.004322703927755356f, 0.007887128740549088f, 0.0037093365099281073f, 0.004673255141824484f, 0.006250048987567425f, 0.005979783367365599f, 0.007977915927767754f, 0.0033544108737260103f, 0.011888676322996616f, 0.007738870102912188f, 0.008705447427928448f, 0.006336313672363758f, 0.01658131740987301f, 0.007918727584183216f, 0.008427474647760391f, 0.0049497508443892f, 0.004906005226075649f, 0.007552690338343382f, 0.01076402235776186f, 0.0066919755190610886f, 0.004169035237282515f, 0.010606215335428715f, 0.0043018897995352745f, 0.008342791348695755f, 0.006512744817882776f, 0.007245440036058426f, 0.008504560217261314f, 0.006158057134598494f, 0.007019778247922659f, 0.003984055947512388f, 0.0038474665489047766f, 0.005806310102343559f, 0.007163700647652149f, 0.006676054559648037f, 0.0045003886334598064f, 0.003940967842936516f, 0.01175945159047842f, 0.00620252313092351f, 0.005257067736238241f, 0.00516428891569376f, 0.004260374698787928f, 0.007913506589829922f, 0.003943708259612322f, 0.004354347009211779f, 0.010878470726311207f, 0.007227164693176746f, 0.0032809681724756956f, 0.012036510743200779f, 0.005365744698792696f, 0.008901214227080345f, 0.004034656099975109f, 0.01409848965704441f, 0.004214693326503038f, 0.00889040157198906f, 0.005268624518066645f, 0.00911686196923256f, 0.004193889908492565f, 0.008518385700881481f, 0.003312684129923582f, 0.009533052332699299f, 0.008903010748326778f, 0.008767041377723217f, 0.007108776364475489f, 0.007034999318420887f, 0.010047709569334984f, 0.0016874655848369002f, 0.0036404940765351057f, 0.0038921809755265713f, 0.005296319257467985f, 0.005525047890841961f, 0.008227328769862652f, 0.012470416724681854f, 0.008029087446630001f, 0.0030324335675686598f, 0.00844239816069603f, 0.007947669364511967f, 0.00486752251163125f, 0.0072569348849356174f, 0.011589831672608852f, 0.009012364782392979f, 0.0075883581303060055f, 0.009484557434916496f, 0.0072822063229978085f, 0.009865272790193558f, 0.004644454922527075f, 0.011478201486170292f, 0.013903124257922173f, 0.0020181993022561073f, 0.007775555830448866f, 0.006557657849043608f, 0.007489215582609177f, 0.007749947719275951f, 0.008222205564379692f, 0.01748838648200035f, 0.005336846690624952f, 0.0031399407889693975f, 0.007260388229042292f, 0.003965334035456181f, 0.010238264687359333f, 0.007875682786107063f, 0.004280536435544491f, 0.0031198973301798105f, 0.004583634436130524f, 0.010774611495435238f, 0.008780398406088352f, 0.006941556930541992f, 0.0034370971843600273f, 0.005719991400837898f, 0.00849334616214037f, 0.0019104680977761745f, 0.007939971052110195f, 0.004269847646355629f, 0.008628846146166325f, 0.005875539965927601f, 0.008201944641768932f, 0.004182896111160517f, 0.01193521823734045f, 0.0056554172188043594f, 0.0039446852169930935f, 0.005460361950099468f, 0.005294616799801588f, 0.007498346734791994f, 0.007024900056421757f, 0.006701013073325157f, 0.008769652806222439f, 0.009431871585547924f, 0.008609435521066189f, 0.008861630223691463f, 0.00542304664850235f, 0.0063077108934521675f, 0.010764732025563717f, 0.004431809764355421f, 0.006525872275233269f, 0.004430398344993591f, 0.011294975876808167f, 0.002772238105535507f, 0.009516576305031776f, 0.006242371164262295f, 0.011303672567009926f, 0.012141205370426178f, 0.007119620684534311f, 0.009603097103536129f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #112 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_93_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.016754260286688805f),
    AI_PACK_INTQ_ZP(17)))

/* Int quant #113 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_93_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 105,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00681808078661561f, 0.006617003586143255f, 0.0063285259529948235f, 0.007653718814253807f, 0.006728851702064276f, 0.004885767120867968f, 0.008059711195528507f, 0.00844562891870737f, 0.005939574912190437f, 0.006256451830267906f, 0.005030635744333267f, 0.005803712643682957f, 0.0068100024946033955f, 0.009007195942103863f, 0.005803508218377829f, 0.00607227673754096f, 0.00794786773622036f, 0.006099992897361517f, 0.006500182673335075f, 0.005399185232818127f, 0.008291644044220448f, 0.004939984064549208f, 0.007080738432705402f, 0.008155380375683308f, 0.003317315364256501f, 0.008062745444476604f, 0.0077562155202031136f, 0.008388800546526909f, 0.007014215923845768f, 0.008533357642591f, 0.006112110801041126f, 0.008322206325829029f, 0.009192022494971752f, 0.005794378463178873f, 0.007561312522739172f, 0.005671042017638683f, 0.007647619117051363f, 0.00587462168186903f, 0.006079797632992268f, 0.006317808758467436f, 0.005780559033155441f, 0.006199989467859268f, 0.006758920848369598f, 0.008330130018293858f, 0.007158929947763681f, 0.00690441532060504f, 0.007829391397535801f, 0.005269122309982777f, 0.005497083533555269f, 0.007311160210520029f, 0.005973448511213064f, 0.005087795667350292f, 0.007393963169306517f, 0.007772363256663084f, 0.006269934121519327f, 0.0056654419749975204f, 0.007844305597245693f, 0.0066080582328140736f, 0.01022172812372446f, 0.007435367442667484f, 0.006382277235388756f, 0.008024043403565884f, 0.00806223414838314f, 0.008388057351112366f, 0.0072634052485227585f, 0.008236209861934185f, 0.008254626765847206f, 0.006887784227728844f, 0.008475865237414837f, 0.006163587793707848f, 0.007207611110061407f, 0.006444479338824749f, 0.008104464039206505f, 0.006683997344225645f, 0.007263530511409044f, 0.006193107925355434f, 0.006974957883358002f, 0.0071734157390892506f, 0.008451140485703945f, 0.009070037864148617f, 0.005803084000945091f, 0.00915132462978363f, 0.004667447879910469f, 0.0049553667195141315f, 0.005891238804906607f, 0.009020318277180195f, 0.005296381656080484f, 0.006618520710617304f, 0.0080192806199193f, 0.006952215917408466f, 0.007742237765341997f, 0.006672864779829979f, 0.00624527782201767f, 0.00632478715851903f, 0.006820505950599909f, 0.007378796581178904f, 0.006455563008785248f, 0.006894140969961882f, 0.006639205850660801f, 0.00722795445472002f, 0.005953148473054171f, 0.006304255221039057f, 0.006396964658051729f, 0.007224662229418755f, 0.008609244599938393f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #114 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_95_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02619134448468685f),
    AI_PACK_INTQ_ZP(42)))

/* Int quant #115 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_95_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 630,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0016001677140593529f, 0.0012334657367318869f, 0.0014699386665597558f, 0.0014066857984289527f, 0.0015106357168406248f, 0.0014517271192744374f, 0.0014768652617931366f, 0.0014737421879544854f, 0.0011234914418309927f, 0.0014032601611688733f, 0.0012834575027227402f, 0.0017910678870975971f, 0.0019595669582486153f, 0.0013544282410293818f, 0.0013061428908258677f, 0.001653623185120523f, 0.0016941059147939086f, 0.0007423849892802536f, 0.00148898980114609f, 0.0016956053441390395f, 0.001288693631067872f, 0.0017256381688639522f, 0.0012692726450040936f, 0.0016581072704866529f, 0.0013365276390686631f, 0.001538426149636507f, 0.0013681318378075957f, 0.0016067386604845524f, 0.0014960551634430885f, 0.0014337265165522695f, 0.001663579954765737f, 0.0012939779553562403f, 0.0009424353484064341f, 0.0015766362193971872f, 0.0021247791592031717f, 0.00046871454105712473f, 0.0014845391269773245f, 0.0013495262246578932f, 0.001762084080837667f, 0.0016740491846576333f, 0.0016707469476386905f, 0.0010342434979975224f, 0.0019832225516438484f, 0.0014348846161738038f, 0.0015529096126556396f, 0.0017089846078306437f, 0.0017088109161704779f, 0.0014480195241048932f, 0.0013521313667297363f, 0.0015317206270992756f, 0.0015354997012764215f, 0.0017473631305620074f, 0.0015832429053261876f, 0.001529238885268569f, 0.0015928165521472692f, 0.0013966860715299845f, 0.00122297543566674f, 0.0018240931676700711f, 0.0010929846903309226f, 0.0015878357226029038f, 0.0016335115069523454f, 0.0017624448519200087f, 0.0015446178149431944f, 0.0017016828060150146f, 0.0012080813758075237f, 0.0019003296038135886f, 0.0015636070165783167f, 0.002020720625296235f, 0.0012069264193996787f, 0.0012656523613259196f, 0.001835562870837748f, 0.0016116437036544085f, 0.001850017230026424f, 0.0019224612042307854f, 0.0015966028440743685f, 0.001649500336498022f, 0.0015895115211606026f, 0.0012474311515688896f, 0.0015657363692298532f, 0.0014415935147553682f, 0.0017705647042021155f, 0.0015005345921963453f, 0.0004022422945126891f, 0.0022332314401865005f, 0.00177600362803787f, 0.001779930549673736f, 0.0015276474878191948f, 0.0018110510427504778f, 0.0013033065479248762f, 0.0015315220225602388f, 0.0012982889311388135f, 0.0015688305720686913f, 0.0014858522918075323f, 0.0020454355981200933f, 0.0016550825675949454f, 0.0020645710173994303f, 0.0016396061982959509f, 0.0017586576286703348f, 0.0013753785751760006f, 0.0018624658696353436f, 0.0015074878465384245f, 0.0015972739784047008f, 0.0017406928818672895f, 0.0014816264156252146f, 0.0019573986064642668f, 0.0002500390401110053f, 0.0015046705957502127f, 0.0011478561209514737f, 0.001793509116396308f, 0.001862266450189054f, 0.0018524607876315713f, 0.002401913981884718f, 0.0015264946268871427f, 0.0016447046073153615f, 0.0017508926102891564f, 0.0017896166536957026f, 0.0016107611590996385f, 0.001479578553698957f, 0.001245490275323391f, 0.0012551118852570653f, 0.001614607754163444f, 0.001692053396254778f, 0.0011995224049314857f, 0.001571675413288176f, 0.0009171079145744443f, 0.001852670917287469f, 0.0014044878771528602f, 0.0013942740624770522f, 0.0010847573867067695f, 0.0013111538719385862f, 0.001584418467245996f, 0.0016811968525871634f, 0.0012394037330523133f, 0.0014511834597215056f, 0.0020026189740747213f, 0.0013748864876106381f, 0.0015719369985163212f, 0.0013789355289191008f, 0.0019427103688940406f, 0.0016699503175914288f, 0.0014672732213512063f, 0.0011047240113839507f, 0.001646428951062262f, 0.00169533456210047f, 0.0016672606579959393f, 0.0014606440672650933f, 0.0013334053801372647f, 0.0018240567296743393f, 0.00116196577437222f, 0.0018705824622884393f, 0.0013016849989071488f, 0.001679925830103457f, 0.0020132428035140038f, 0.0014491330366581678f, 0.001838391413912177f, 0.0014351194258779287f, 0.0015470448415726423f, 0.001223976956680417f, 0.0013049152912572026f, 0.001370699843391776f, 0.0016552441520616412f, 0.0023422343656420708f, 0.0016710652271285653f, 0.0012970806565135717f, 0.0016465791268274188f, 0.001437220023944974f, 0.001616448163986206f, 0.0014456958742812276f, 0.0019049419788643718f, 0.0012929302174597979f, 0.0018431969219818711f, 0.0013945824466645718f, 0.0012633372098207474f, 0.0018338861409574747f, 0.0016136664198711514f, 0.0016583327669650316f, 0.001533959060907364f, 0.001608842983841896f, 0.0016502231592312455f, 0.0013829943491145968f, 0.0016665582079440355f, 0.00179219339042902f, 0.0015375384828075767f, 0.0013744393363595009f, 0.001392330857925117f, 0.0015903367893770337f, 0.0014778010081499815f, 0.0015363519778475165f, 0.0016774669056758285f, 0.0020534698851406574f, 0.0009564853389747441f, 0.0018564077327027917f, 0.001799814053811133f, 0.0016240689437836409f, 0.002001731190830469f, 0.0016092973528429866f, 0.002422348828986287f, 0.0016451103147119284f, 0.0011924076825380325f, 0.0018321997486054897f, 0.0016757543198764324f, 0.0017299953615292907f, 0.0012468092609196901f, 0.0017667164793238044f, 0.0020776549354195595f, 0.0008840695954859257f, 0.0017014266923069954f, 0.001875647809356451f, 0.0018591154366731644f, 0.0017523341812193394f, 0.0012831503991037607f, 0.0022715844679623842f, 0.0016199558740481734f, 0.001851500477641821f, 0.0016173834446817636f, 0.001587588107213378f, 0.0016760271973907948f, 0.00203429302200675f, 0.001621172414161265f, 0.0013908062828704715f, 0.0017135980306193233f, 0.0014337595785036683f, 0.0016656707739457488f, 0.00189901830162853f, 0.0018755060154944658f, 0.001341764465905726f, 0.0018285284750163555f, 0.0015312922187149525f, 0.0013597739161923528f, 0.001292805653065443f, 0.0012698377249762416f, 0.0013961150543764234f, 0.0021424556616693735f, 0.001549932174384594f, 0.0015255362959578633f, 0.0016312005463987589f, 0.001696350984275341f, 0.0016138178762048483f, 0.0017116609960794449f, 0.0013571766903623939f, 0.0013649631291627884f, 0.0013996890047565103f, 0.0010330700315535069f, 0.0016886669909581542f, 0.0010583780240267515f, 0.0014710339019075036f, 0.001653754967264831f, 0.0018543470650911331f, 0.0011923143174499273f, 0.0014088153839111328f, 0.0015050286892801523f, 0.001679214183241129f, 0.0015599711332470179f, 0.0021503414027392864f, 0.0016967358533293009f, 0.0018232711590826511f, 0.0012078317813575268f, 0.0014573564985767007f, 0.001550799235701561f, 0.002140848897397518f, 0.001035714871250093f, 0.0017000235384330153f, 0.001358916168101132f, 0.0022237137891352177f, 0.001773860421963036f, 0.001352532533928752f, 0.0015329588204622269f, 0.001663411152549088f, 0.0014472240582108498f, 0.0015933194663375616f, 0.001333672902546823f, 0.0014796140603721142f, 0.001517881522886455f, 0.001405108254402876f, 0.0014156405813992023f, 0.001356590073555708f, 0.0017615047981962562f, 0.001396730775013566f, 0.001423426903784275f, 0.0018201672937721014f, 0.0013458579778671265f, 0.0020015276968479156f, 0.0016222128178924322f, 0.0017661682795733213f, 0.0017036081990227103f, 0.0025023394264280796f, 0.0017521759727969766f, 0.0017017527716234326f, 0.0010151168098673224f, 0.0016570062143728137f, 0.0015321025857701898f, 0.0018651076825335622f, 0.0016999016515910625f, 0.0015425211749970913f, 0.0020770628470927477f, 0.001527712563984096f, 0.0013079706113785505f, 0.0012126956135034561f, 0.0011184447212144732f, 0.00177427486050874f, 0.0022184248082339764f, 0.001339029404334724f, 0.0007723225862719119f, 0.001650125253945589f, 0.0015853708609938622f, 0.0016592754982411861f, 0.0008309126133099198f, 0.0014156701508909464f, 0.001598084345459938f, 0.001805173815228045f, 0.0016367848729714751f, 0.0013601673999801278f, 0.0018096506828442216f, 0.0015532639808952808f, 0.0014887064462527633f, 0.001510931528173387f, 0.0014294045977294445f, 0.001459697145037353f, 0.0023169054184108973f, 0.0016050867270678282f, 0.001757979509420693f, 0.00134793552570045f, 0.0015499652363359928f, 0.0016768609639257193f, 0.001789345988072455f, 0.0019637946970760822f, 0.001330015016719699f, 0.001657014829106629f, 0.0018878648988902569f, 0.0016847079386934638f, 0.0019694147631525993f, 0.0021769728045910597f, 0.001219076686538756f, 0.0013325922191143036f, 0.0015797566156834364f, 0.0021014537196606398f, 0.0023707314394414425f, 0.0014969371259212494f, 0.001648088451474905f, 0.0016737575642764568f, 0.0014228182844817638f, 0.0017882270039990544f, 0.001356951193884015f, 0.0013987995916977525f, 0.0015661310171708465f, 0.0012294023763388395f, 0.0016158070648089051f, 0.0016473238356411457f, 0.0011884908890351653f, 0.0018211271381005645f, 0.001396918436512351f, 0.0013525927206501365f, 0.0016327910125255585f, 0.0019120544893667102f, 0.002044237917289138f, 0.0014009411679580808f, 0.0014812260633334517f, 0.0017124534351751208f, 0.0016147223068401217f, 0.0014192427042871714f, 0.00187664944678545f, 0.0014729569666087627f, 0.0013556535122916102f, 0.0017783960793167353f, 0.001511062728241086f, 0.002078642137348652f, 0.001471246243454516f, 0.001648236415348947f, 0.0017227272037416697f, 0.0016585863195359707f, 0.0016950295539572835f, 0.0014631334925070405f, 0.0014433542964980006f, 0.0015771317994222045f, 0.0013745781034231186f, 0.0018285491969436407f, 0.001695894869044423f, 0.001381832524202764f, 0.0012947424547746778f, 0.0014467875007539988f, 0.0014688752125948668f, 0.001321059768088162f, 0.001465636887587607f, 0.001562061021104455f, 0.0017564075533300638f, 0.0015787255251780152f, 0.0019982238300144672f, 0.002254192717373371f, 0.00127855793107301f, 0.0016107590636238456f, 0.0012683722889050841f, 0.0015116650611162186f, 0.0015342605765908957f, 0.0013032956048846245f, 0.0014578254194930196f, 0.0009975818684324622f, 0.0020766460802406073f, 0.001756178680807352f, 0.0012093123514205217f, 0.00120847939979285f, 0.0017064039129763842f, 0.0017158829141408205f, 0.001085182884708047f, 0.0011743041686713696f, 0.0015570461982861161f, 0.0010175298666581511f, 0.0012742336839437485f, 0.0019026215886697173f, 0.0019268784672021866f, 0.0018837405368685722f, 0.0023877103812992573f, 0.0015314066549763083f, 0.0014597896952182055f, 0.0010845874203369021f, 0.0017864207038655877f, 0.0015090941451489925f, 0.0013908002292737365f, 0.0013280598213896155f, 0.0015340298414230347f, 0.001491309842094779f, 0.0014453683979809284f, 0.0011452276958152652f, 0.0022138976491987705f, 0.00102769595105201f, 0.001847538398578763f, 0.0013776920968666673f, 0.0017083832062780857f, 0.0015681155491620302f, 0.0017653884133324027f, 0.0014954641228541732f, 0.0013311525108292699f, 0.0014005631674081087f, 0.0021935098338872194f, 0.0013104698155075312f, 0.001216647564433515f, 0.0014786291867494583f, 0.001598745584487915f, 0.0014542272547259927f, 0.001134791411459446f, 0.0021963634062558413f, 0.0013970810687169433f, 0.0013642280828207731f, 0.00025406136410310864f, 0.0011871737660840154f, 0.0015202490612864494f, 0.001470251358114183f, 0.0012478264980018139f, 0.0015298613579943776f, 0.0018210288835689425f, 0.001548304338939488f, 0.0013263080036267638f, 0.0013327699853107333f, 0.0011482741683721542f, 0.0015188802499324083f, 0.0019119365606456995f, 0.001327392179518938f, 0.0023702436592429876f, 0.0017748534446582198f, 0.0014363047666847706f, 0.001314304186962545f, 0.0013949517160654068f, 0.001216176780872047f, 0.001329702790826559f, 0.0018519534496590495f, 0.002135476330295205f, 0.0015068539651110768f, 0.001687707263045013f, 0.0016660597175359726f, 0.0019781040027737617f, 0.0015231918077915907f, 0.0011119124246761203f, 0.0012498152209445834f, 0.0012819105759263039f, 0.0012624463997781277f, 0.001506489235907793f, 0.001092235674150288f, 0.0020415266044437885f, 0.0016163665568456054f, 0.0020701673347502947f, 0.0012940224260091782f, 0.001147276721894741f, 0.001964176306501031f, 0.0016058554174378514f, 0.0019280279520899057f, 0.002007283503189683f, 0.0020329528488218784f, 0.0014971118653193116f, 0.00329349166713655f, 0.001755954697728157f, 0.0017320460174232721f, 0.0013776575215160847f, 0.0014673525001853704f, 0.001994057558476925f, 0.0014643828617408872f, 0.0017503227572888136f, 0.0015154394786804914f, 0.0014814180321991444f, 0.0015655363677069545f, 0.0018156152218580246f, 0.0014482010155916214f, 0.0014518299140036106f, 0.0015856107929721475f, 0.0012281109811738133f, 0.0017591587966307998f, 0.0014306330122053623f, 0.0020129424519836903f, 0.0018114284612238407f, 0.002248614327982068f, 0.0013580978848040104f, 0.001500102342106402f, 0.001177554135210812f, 0.0012696880148723722f, 0.001252974383533001f, 0.0017912907060235739f, 0.0016168830916285515f, 0.00184705201536417f, 0.0016254479996860027f, 0.0014920124085620046f, 0.0016377510037273169f, 0.002032822696492076f, 0.0019102897495031357f, 0.001298184273764491f, 0.0016167748253792524f, 0.001937315915711224f, 0.0020573551300913095f, 0.0017184774624183774f, 0.0012407756876200438f, 0.0017722694901749492f, 0.0015431970823556185f, 0.0016997394850477576f, 0.001230347086675465f, 0.0014043888077139854f, 0.001563548343256116f, 0.00138891173992306f, 0.0019809610676020384f, 0.0016192382900044322f, 0.0016165415290743113f, 0.00136274890974164f, 0.0014533611247316003f, 0.0014131080824881792f, 0.0017968572210520506f, 0.0013834000565111637f, 0.0019193197367712855f, 0.0009845540625974536f, 0.0011764535447582603f, 0.0016978044295683503f, 0.00129218609072268f, 0.0015344492858275771f, 0.0019250340992584825f, 0.0013142486568540335f, 0.0017302515916526318f, 0.0016260487027466297f, 0.001582839759066701f, 0.0009372016065753996f, 0.0010982376988977194f, 0.0016455043805763125f, 0.0013282822910696268f, 0.0015674715396016836f, 0.0012505551567301154f, 0.0017864553956314921f, 0.001956738531589508f, 0.0016392673132941127f, 0.0014964365400373936f, 0.0016314609674736857f, 0.0010109818540513515f, 0.0015088514192029834f, 0.0012789603788405657f, 0.00128269474953413f, 0.0018222145736217499f, 0.0014385950053110719f, 0.0018969711381942034f, 0.0016743714222684503f, 0.0013957279734313488f, 0.0014083624118939042f, 0.0015031573129817843f, 0.0016028044046834111f, 0.0014398976927623153f, 0.001984184607863426f, 0.0018775466596707702f, 0.0010025836527347565f, 0.0019155832706019282f, 0.0019490579143166542f, 0.0019119210774078965f, 0.0016877837479114532f, 0.001438432140275836f, 0.0014586561592295766f, 0.0015731560997664928f, 0.0016519870841875672f, 0.0012020430294796824f, 0.0016884966753423214f, 0.0019431817345321178f, 0.0015445033786818385f, 0.0020290748216211796f, 0.001323146396316588f, 0.0019954051822423935f, 0.0008974726079031825f, 0.0014089886099100113f, 0.0021255987230688334f, 0.002043480519205332f, 0.0013643052661791444f, 0.0015804662834852934f, 0.0011638571741059422f, 0.0021866806782782078f, 0.0020869181025773287f, 0.00160410616081208f, 0.002159366849809885f, 0.0015669980784878135f, 0.001671504694968462f, 0.0002982041914947331f, 0.0017356544267386198f, 0.0015721410745754838f, 0.001575222471728921f, 0.001484231324866414f, 0.0025401569437235594f, 0.0014815154718235135f, 0.0014127142494544387f, 0.0012697026832029223f, 0.00171038624830544f, 0.0015324490377679467f, 0.0013883585343137383f, 0.0012586620869114995f, 0.0017306378576904535f, 0.002897788304835558f, 0.0015724702971056104f, 0.0014302089111879468f, 0.001495224772952497f, 0.0016727751353755593f, 0.0017150358762592077f, 0.001673746039159596f, 0.0017743896460160613f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #116 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_98_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.008793310262262821f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #117 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_98_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.001755942008458078f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #118 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_98_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 630,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.014896184206008911f, 0.013302681036293507f, 0.01751481369137764f, 0.006193042732775211f, 0.01305793970823288f, 0.006651993840932846f, 0.012462086044251919f, 0.005111720412969589f, 0.004826850723475218f, 0.004312465433031321f, 0.004293286707252264f, 0.009867041371762753f, 0.009173299185931683f, 0.010634480975568295f, 0.011050312779843807f, 0.01639956794679165f, 0.007149588316679001f, 0.00900944508612156f, 0.008606014773249626f, 0.010059663094580173f, 0.00934415590018034f, 0.009292139671742916f, 0.005663901101797819f, 0.005858903285115957f, 0.009276596829295158f, 0.013529172167181969f, 0.008314596489071846f, 0.007286053150892258f, 0.008888345211744308f, 0.007638045120984316f, 0.009463721886277199f, 0.0042077102698385715f, 0.00505483616143465f, 0.007652580738067627f, 0.008353770710527897f, 0.027965165674686432f, 0.010408114641904831f, 0.01041888352483511f, 0.009709022007882595f, 0.010775492526590824f, 0.012536289170384407f, 0.012346924282610416f, 0.0074300989508628845f, 0.009234185330569744f, 0.013024731539189816f, 0.004905800335109234f, 0.00806483905762434f, 0.01462638285011053f, 0.008361457847058773f, 0.008092199452221394f, 0.007456246297806501f, 0.0101397093385458f, 0.011657380498945713f, 0.012741616927087307f, 0.005880344659090042f, 0.009686128236353397f, 0.006303944159299135f, 0.01193628367036581f, 0.0047973510809242725f, 0.007627876941114664f, 0.016928579658269882f, 0.005630704574286938f, 0.005443753208965063f, 0.009479348547756672f, 0.009709986858069897f, 0.007919193245470524f, 0.0077832844108343124f, 0.0045707253739237785f, 0.004164409823715687f, 0.007007775362581015f, 0.024393998086452484f, 0.010080788284540176f, 0.015220588073134422f, 0.014324473217129707f, 0.007511101197451353f, 0.011721858754754066f, 0.0065520163625478745f, 0.009116572327911854f, 0.012327069416642189f, 0.02245987206697464f, 0.011546052061021328f, 0.010702837258577347f, 0.01641320064663887f, 0.011798256076872349f, 0.008751011453568935f, 0.012752450071275234f, 0.011571706272661686f, 0.00823877938091755f, 0.016000889241695404f, 0.02746455743908882f, 0.013607433065772057f, 0.009528313763439655f, 0.0074975877068936825f, 0.00824963953346014f, 0.009331949055194855f, 0.005632050801068544f, 0.009708235040307045f, 0.013506044633686543f, 0.00411780271679163f, 0.009636797942221165f, 0.005729291588068008f, 0.006622293032705784f, 0.009040327742695808f, 0.007734847720712423f, 0.0068319085985422134f, 0.007094935979694128f, 0.013287204317748547f, 0.004037703387439251f, 0.00744669372215867f, 0.008195162750780582f, 0.006485369522124529f, 0.01045125350356102f, 0.010321398265659809f, 0.01155935414135456f, 0.00860104151070118f, 0.012234725058078766f, 0.00691480515524745f, 0.010418352670967579f, 0.005130953621119261f, 0.02084464766085148f, 0.008909443393349648f, 0.004404863342642784f, 0.018274420872330666f, 0.011714089661836624f, 0.004031972028315067f, 0.010999598540365696f, 0.009633303619921207f, 0.012062791734933853f, 0.013760167174041271f, 0.007847308181226254f, 0.01797831989824772f, 0.00841408222913742f, 0.019364241510629654f, 0.012239711359143257f, 0.021149829030036926f, 0.013150348328053951f, 0.009032770991325378f, 0.009615113027393818f, 0.007450171280652285f, 0.012641191482543945f, 0.005874738562852144f, 0.010237647220492363f, 0.007906695827841759f, 0.008052960969507694f, 0.008265889249742031f, 0.010485207661986351f, 0.0045482623390853405f, 0.00481311185285449f, 0.008279713802039623f, 0.007897759787738323f, 0.0061529241502285f, 0.005905787460505962f, 0.00949683878570795f, 0.006104978267103434f, 0.009176303632557392f, 0.00938866101205349f, 0.012053372338414192f, 0.004631925839930773f, 0.010650507174432278f, 0.0045763300731778145f, 0.018878892064094543f, 0.004641264211386442f, 0.009637745097279549f, 0.011335145682096481f, 0.018034782260656357f, 0.008296320214867592f, 0.006167590152472258f, 0.004648408852517605f, 0.007342550437897444f, 0.011023404076695442f, 0.00915518868714571f, 0.01389498170465231f, 0.00845562294125557f, 0.008243540301918983f, 0.011829893104732037f, 0.010387231595814228f, 0.012219059281051159f, 0.006313969846814871f, 0.006958730053156614f, 0.010887101292610168f, 0.005693269427865744f, 0.008648018352687359f, 0.00916918646544218f, 0.016193358227610588f, 0.008151158690452576f, 0.01157861202955246f, 0.00860881619155407f, 0.010151783935725689f, 0.006531563121825457f, 0.013476111926138401f, 0.0069640143774449825f, 0.008834388107061386f, 0.011004582978785038f, 0.00785032194107771f, 0.0070718759670853615f, 0.010655665770173073f, 0.005173835437744856f, 0.007208656053990126f, 0.0038624631706625223f, 0.009519558399915695f, 0.008501007221639156f, 0.013271532952785492f, 0.004926768597215414f, 0.009471512399613857f, 0.007415644824504852f, 0.003967546857893467f, 0.01337698195129633f, 0.007451466750353575f, 0.007715361192822456f, 0.013009078800678253f, 0.0048488592728972435f, 0.007012628950178623f, 0.014172456227242947f, 0.010890262201428413f, 0.008656488731503487f, 0.013721191324293613f, 0.007967100478708744f, 0.010930649936199188f, 0.004416022915393114f, 0.004035152029246092f, 0.01953771337866783f, 0.004783331882208586f, 0.00972320418804884f, 0.010600251145660877f, 0.015259885229170322f, 0.011414614506065845f, 0.007861008867621422f, 0.0047460682690143585f, 0.006699250545352697f, 0.009821427054703236f, 0.004407552536576986f, 0.0058559272438287735f, 0.015452315099537373f, 0.005004589911550283f, 0.01011215802282095f, 0.010108860209584236f, 0.011355625465512276f, 0.01315399445593357f, 0.00887306872755289f, 0.011338657699525356f, 0.008942415937781334f, 0.014043622650206089f, 0.01158211100846529f, 0.00854362454265356f, 0.00683774845674634f, 0.004678103141486645f, 0.009604306891560555f, 0.015496674925088882f, 0.005329640116542578f, 0.011707632802426815f, 0.01162627898156643f, 0.008754554204642773f, 0.005583869758993387f, 0.01129249855875969f, 0.01295233890414238f, 0.017338896170258522f, 0.017472930252552032f, 0.0051763649098575115f, 0.006865981034934521f, 0.0047450377605855465f, 0.004625489469617605f, 0.006108388304710388f, 0.013952042907476425f, 0.021017922088503838f, 0.012564391829073429f, 0.004537166561931372f, 0.005913797300308943f, 0.00435399217531085f, 0.017528831958770752f, 0.009871188551187515f, 0.014830696396529675f, 0.014712783508002758f, 0.007463601417839527f, 0.009914892725646496f, 0.008650406263768673f, 0.008398675359785557f, 0.01335474755614996f, 0.004263485316187143f, 0.006348709110170603f, 0.010883829556405544f, 0.017053768038749695f, 0.008151598274707794f, 0.0048637292347848415f, 0.004950039554387331f, 0.013223327696323395f, 0.007470365148037672f, 0.007652594242244959f, 0.01052649412304163f, 0.0037670033052563667f, 0.006247341632843018f, 0.004614661913365126f, 0.005306365434080362f, 0.008416179567575455f, 0.01082548312842846f, 0.006855440326035023f, 0.00875555258244276f, 0.010859579779207706f, 0.004358126316219568f, 0.014072013087570667f, 0.007843284867703915f, 0.012616592459380627f, 0.00868278555572033f, 0.009536707773804665f, 0.013292364776134491f, 0.011727752164006233f, 0.004811802413314581f, 0.003493074094876647f, 0.026042509824037552f, 0.006618885323405266f, 0.017318392172455788f, 0.009218339808285236f, 0.006924771703779697f, 0.006874666083604097f, 0.0067775920033454895f, 0.007514425087720156f, 0.012162992730736732f, 0.010485207661986351f, 0.011845964007079601f, 0.010146294720470905f, 0.007845195010304451f, 0.006218975875526667f, 0.006849329452961683f, 0.010127690620720387f, 0.006748673971742392f, 0.009477210231125355f, 0.0049747284501791f, 0.010715119540691376f, 0.011419343762099743f, 0.009825845248997211f, 0.01378205418586731f, 0.006835779640823603f, 0.007049956824630499f, 0.01420335192233324f, 0.011024403385818005f, 0.009780793450772762f, 0.005419101566076279f, 0.004488098435103893f, 0.00881632324308157f, 0.00512882973998785f, 0.0053437440656125546f, 0.014070157893002033f, 0.008847548626363277f, 0.00852255616337061f, 0.010420351289212704f, 0.005451496224850416f, 0.00797559879720211f, 0.016694387421011925f, 0.0049711596220731735f, 0.004142425488680601f, 0.012888538651168346f, 0.009789922274649143f, 0.004391247872263193f, 0.011138452216982841f, 0.007170438300818205f, 0.005594143643975258f, 0.011939946562051773f, 0.009367191232740879f, 0.006996190175414085f, 0.012703333981335163f, 0.015792876482009888f, 0.009128243662416935f, 0.008462595753371716f, 0.014037217944860458f, 0.008399860933423042f, 0.012060401029884815f, 0.010982541367411613f, 0.006200446281582117f, 0.017122168093919754f, 0.0038684033788740635f, 0.00722266361117363f, 0.01971171237528324f, 0.020487159490585327f, 0.010003762319684029f, 0.0063440254889428616f, 0.004127909429371357f, 0.0074636442586779594f, 0.00873515009880066f, 0.008977318182587624f, 0.009810502640902996f, 0.006528974045068026f, 0.011715171858668327f, 0.013783641159534454f, 0.024136781692504883f, 0.012307286262512207f, 0.008930712006986141f, 0.013544296845793724f, 0.007795974146574736f, 0.010436148382723331f, 0.004480164032429457f, 0.012305935844779015f, 0.013316968455910683f, 0.009512430988252163f, 0.009885207749903202f, 0.01503964513540268f, 0.005339559633284807f, 0.004408479202538729f, 0.006669661961495876f, 0.007613544352352619f, 0.007785892579704523f, 0.004409369081258774f, 0.005896487273275852f, 0.010920211672782898f, 0.017060672864317894f, 0.003542862134054303f, 0.007262216880917549f, 0.00471092201769352f, 0.010502743534743786f, 0.009552850387990475f, 0.011862390674650669f, 0.011387432925403118f, 0.0078001124784350395f, 0.014205371960997581f, 0.012871937826275826f, 0.004004771821200848f, 0.007232278119772673f, 0.010408783331513405f, 0.007845746353268623f, 0.010653145611286163f, 0.009261096827685833f, 0.008127846755087376f, 0.0134723000228405f, 0.01285055372864008f, 0.004632609896361828f, 0.004263995680958033f, 0.00876090582460165f, 0.009720562025904655f, 0.011308279819786549f, 0.007837731391191483f, 0.009002014063298702f, 0.014582793228328228f, 0.009804291650652885f, 0.005294899456202984f, 0.007602819241583347f, 0.004594050347805023f, 0.004868112970143557f, 0.008189653977751732f, 0.004521522205322981f, 0.007628313265740871f, 0.0036059191916137934f, 0.009560087695717812f, 0.014590694569051266f, 0.013593184761703014f, 0.005019863601773977f, 0.011125138960778713f, 0.028433244675397873f, 0.008565174415707588f, 0.0038302671164274216f, 0.014448625966906548f, 0.019437715411186218f, 0.01542224083095789f, 0.023100977763533592f, 0.005929249804466963f, 0.004757830873131752f, 0.012772577814757824f, 0.006011324469000101f, 0.008936246857047081f, 0.00476466678082943f, 0.01242380402982235f, 0.008100487291812897f, 0.011614846996963024f, 0.00957444217056036f, 0.01830681413412094f, 0.006047008093446493f, 0.00725356163457036f, 0.008347333408892155f, 0.008914954960346222f, 0.011015556752681732f, 0.010688555426895618f, 0.008570664562284946f, 0.012456702068448067f, 0.011874204501509666f, 0.003889424493536353f, 0.012013677507638931f, 0.006158126518130302f, 0.009507309645414352f, 0.00823292601853609f, 0.011311354115605354f, 0.01435005571693182f, 0.005460913293063641f, 0.006352364085614681f, 0.019390907138586044f, 0.007880955003201962f, 0.017103416845202446f, 0.01350963395088911f, 0.005262092221528292f, 0.012713576667010784f, 0.01445514801889658f, 0.007934012450277805f, 0.005785512272268534f, 0.010923763737082481f, 0.007354766596108675f, 0.0074965511448681355f, 0.005373730324208736f, 0.010263051837682724f, 0.008404489606618881f, 0.005781686399132013f, 0.00868339091539383f, 0.011888721957802773f, 0.011488121002912521f, 0.015021679922938347f, 0.007530366536229849f, 0.004679262638092041f, 0.003786997636780143f, 0.009825595654547215f, 0.00807862263172865f, 0.01018510665744543f, 0.00736900744959712f, 0.006272369530051947f, 0.01221001148223877f, 0.0072494130581617355f, 0.0168047733604908f, 0.006399109493941069f, 0.004509354941546917f, 0.01308551337569952f, 0.02270457334816456f, 0.0069350386038422585f, 0.008941293694078922f, 0.015573682263493538f, 0.013686882331967354f, 0.005418210290372372f, 0.016440700739622116f, 0.01011591125279665f, 0.01153164729475975f, 0.008251946419477463f, 0.009662307798862457f, 0.00970220286399126f, 0.008184035308659077f, 0.019645553082227707f, 0.00765783479437232f, 0.010125339962542057f, 0.0052291410975158215f, 0.012098653241991997f, 0.0248153917491436f, 0.013895759359002113f, 0.010285715572535992f, 0.006792594213038683f, 0.012285088188946247f, 0.011640053242444992f, 0.004024518188089132f, 0.00405093701556325f, 0.008052906021475792f, 0.014775401912629604f, 0.006257263477891684f, 0.004223979078233242f, 0.004039047285914421f, 0.014267214573919773f, 0.008346129208803177f, 0.00845497939735651f, 0.008868228644132614f, 0.02106235921382904f, 0.0102459117770195f, 0.009255739860236645f, 0.01615467108786106f, 0.0040047005750238895f, 0.014881087467074394f, 0.011368045583367348f, 0.0074755968526005745f, 0.01040665339678526f, 0.011590887792408466f, 0.005813442636281252f, 0.01233185175806284f, 0.020282365381717682f, 0.011835068464279175f, 0.005666548386216164f, 0.0033276639878749847f, 0.009339422918856144f, 0.012115893885493279f, 0.009783397428691387f, 0.007211103104054928f, 0.021518006920814514f, 0.005782699678093195f, 0.004611955489963293f, 0.013590458780527115f, 0.01282509509474039f, 0.012414350174367428f, 0.004711254499852657f, 0.007797238416969776f, 0.005835029296576977f, 0.008837278001010418f, 0.003869467880576849f, 0.007374771870672703f, 0.018944676965475082f, 0.01047689188271761f, 0.027236364781856537f, 0.020443720743060112f, 0.008456367067992687f, 0.01259898953139782f, 0.011919585056602955f, 0.005783535074442625f, 0.015469771809875965f, 0.008940139785408974f, 0.009205032140016556f, 0.008909013122320175f, 0.007747491355985403f, 0.007660364732146263f, 0.004991811700165272f, 0.01022198423743248f, 0.008809372782707214f, 0.009873408824205399f, 0.010238650254905224f, 0.004055576398968697f, 0.010620498098433018f, 0.010410550981760025f, 0.007185150403529406f, 0.017661161720752716f, 0.010032939724624157f, 0.006356663536280394f, 0.00632787449285388f, 0.014303931966423988f, 0.005593003239482641f, 0.009894856251776218f, 0.007796024903655052f, 0.015843579545617104f, 0.004836970008909702f, 0.00955747440457344f, 0.011033283546566963f, 0.016698570922017097f, 0.012240498326718807f, 0.00958424061536789f, 0.00839011836796999f, 0.012306757271289825f, 0.012661959044635296f, 0.014544690027832985f, 0.008759722113609314f, 0.011509185656905174f, 0.006573872175067663f, 0.00586801627650857f, 0.010762746445834637f, 0.008621572516858578f, 0.012143262661993504f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #119 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_99_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.08807075023651123f),
    AI_PACK_INTQ_ZP(-5)))

/* Int quant #120 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_99_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 211,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.019499175250530243f, 0.01612592488527298f, 0.019782396033406258f, 0.020800461992621422f, 0.02108936384320259f, 0.025377126410603523f, 0.01886700838804245f, 0.01903368905186653f, 0.01930106244981289f, 0.021680573001503944f, 0.02182914689183235f, 0.020656706765294075f, 0.019934220239520073f, 0.022898782044649124f, 0.019972462207078934f, 0.019427619874477386f, 0.02010359615087509f, 0.01899741217494011f, 0.025250639766454697f, 0.025176309049129486f, 0.01949000544846058f, 0.02006569318473339f, 0.020341450348496437f, 0.020154746249318123f, 0.019458355382084846f, 0.023495301604270935f, 0.016274157911539078f, 0.02863272652029991f, 0.020868079736828804f, 0.018536223098635674f, 0.018856190145015717f, 0.016589123755693436f, 0.02250629849731922f, 0.019566770642995834f, 0.02086702175438404f, 0.020144307985901833f, 0.01885075680911541f, 0.018543468788266182f, 0.016835559159517288f, 0.02399509958922863f, 0.017833266407251358f, 0.02402375265955925f, 0.01987561769783497f, 0.01888836733996868f, 0.021769536659121513f, 0.018777674064040184f, 0.024710195139050484f, 0.022762184962630272f, 0.019979743286967278f, 0.02169795148074627f, 0.020282117649912834f, 0.019395532086491585f, 0.024044867604970932f, 0.020807107910513878f, 0.019747626036405563f, 0.01947188936173916f, 0.020884793251752853f, 0.02110983431339264f, 0.022297728806734085f, 0.01745699904859066f, 0.016420064494013786f, 0.02361680194735527f, 0.021292895078659058f, 0.017071451991796494f, 0.023308780044317245f, 0.01928120292723179f, 0.023721808567643166f, 0.026823801919817924f, 0.019050128757953644f, 0.018951643258333206f, 0.021121835336089134f, 0.020737992599606514f, 0.021504834294319153f, 0.020007453858852386f, 0.020700350403785706f, 0.01934238150715828f, 0.02464352734386921f, 0.0184478722512722f, 0.02036784216761589f, 0.01967502385377884f, 0.020020483061671257f, 0.01888803392648697f, 0.01880522444844246f, 0.026430632919073105f, 0.01656993478536606f, 0.02253398858010769f, 0.020400360226631165f, 0.021807104349136353f, 0.02146393060684204f, 0.02046811394393444f, 0.0210551917552948f, 0.02164897322654724f, 0.026546647772192955f, 0.02567761018872261f, 0.02048201858997345f, 0.022084182128310204f, 0.02287626452744007f, 0.018487999215722084f, 0.020374050363898277f, 0.021339690312743187f, 0.019525419920682907f, 0.02081880159676075f, 0.019754666835069656f, 0.024211382493376732f, 0.019077569246292114f, 0.020429488271474838f, 0.020014045760035515f, 0.020972177386283875f, 0.022975049912929535f, 0.02027176506817341f, 0.020753061398863792f, 0.018419835716485977f, 0.019942717626690865f, 0.0194123312830925f, 0.016988154500722885f, 0.023041848093271255f, 0.023016393184661865f, 0.019315268844366074f, 0.018120381981134415f, 0.018813934177160263f, 0.018349582329392433f, 0.019707350060343742f, 0.02183070406317711f, 0.019299503415822983f, 0.01814165897667408f, 0.019644085317850113f, 0.022144857794046402f, 0.020199432969093323f, 0.01982683129608631f, 0.02147608809173107f, 0.021479379385709763f, 0.019371047616004944f, 0.025196071714162827f, 0.020958077162504196f, 0.021860986948013306f, 0.018497856333851814f, 0.01650940626859665f, 0.01861516386270523f, 0.022125428542494774f, 0.024449216201901436f, 0.0212812889367342f, 0.021535851061344147f, 0.02033688873052597f, 0.020197933539748192f, 0.020034778863191605f, 0.021918432787060738f, 0.01848491095006466f, 0.019101396203041077f, 0.019019711762666702f, 0.023302238434553146f, 0.018059017136693f, 0.022487694397568703f, 0.020071115344762802f, 0.01976792886853218f, 0.019464530050754547f, 0.022109635174274445f, 0.01911528781056404f, 0.022212883457541466f, 0.02414424531161785f, 0.01994602382183075f, 0.021092237904667854f, 0.02255549468100071f, 0.0171371903270483f, 0.019002147018909454f, 0.022007208317518234f, 0.017441611737012863f, 0.02063705213367939f, 0.015746664255857468f, 0.019912637770175934f, 0.017283689230680466f, 0.020973464474081993f, 0.019750544801354408f, 0.022728687152266502f, 0.018946385011076927f, 0.023510048165917397f, 0.01680394820868969f, 0.020731111988425255f, 0.02145351655781269f, 0.01728837937116623f, 0.021948592737317085f, 0.02345793880522251f, 0.02062945067882538f, 0.02548425830900669f, 0.022129656746983528f, 0.019327811896800995f, 0.01947556994855404f, 0.017318740487098694f, 0.02139373868703842f, 0.023338329046964645f, 0.019322393462061882f, 0.018564539030194283f, 0.018132803961634636f, 0.02041252888739109f, 0.021384891122579575f, 0.01896945759654045f, 0.017655160278081894f, 0.024362076073884964f, 0.01897931471467018f, 0.02057916298508644f, 0.021450892090797424f, 0.020573774352669716f, 0.020451219752430916f, 0.021648438647389412f, 0.01849752850830555f, 0.020308654755353928f, 0.019180769100785255f, 0.019619548693299294f, 0.02073184959590435f, 0.02279229834675789f, 0.019434966146945953f, 0.01958223059773445f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #121 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_9_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03771140053868294f),
    AI_PACK_INTQ_ZP(0)))

/* Int quant #122 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_9_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 10,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.012074875645339489f, 0.01146192941814661f, 0.009860334917902946f, 0.011568986810743809f, 0.012358338572084904f, 0.013666859827935696f, 0.011325722560286522f, 0.008902719244360924f, 0.015233744867146015f, 0.009857210330665112f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #123 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_11_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.008101058192551136f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #124 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_16_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005663677584379911f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #125 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_20_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.048536352813243866f),
    AI_PACK_INTQ_ZP(7)))

/* Int quant #126 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_22_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007742008194327354f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #127 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_27_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0027105100452899933f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #128 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_2_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007564918138086796f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #129 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_31_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03899594768881798f),
    AI_PACK_INTQ_ZP(16)))

/* Int quant #130 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_33_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0025392286479473114f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #131 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_37_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.04426785185933113f),
    AI_PACK_INTQ_ZP(11)))

/* Int quant #132 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_39_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005431418307125568f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #133 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_44_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0015711281448602676f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #134 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_48_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02676709182560444f),
    AI_PACK_INTQ_ZP(-6)))

/* Int quant #135 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_50_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0014421229716390371f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #136 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_54_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02856886200606823f),
    AI_PACK_INTQ_ZP(-12)))

/* Int quant #137 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_56_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0015313306357711554f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #138 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_60_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.028321227058768272f),
    AI_PACK_INTQ_ZP(-9)))

/* Int quant #139 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_62_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.003416813211515546f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #140 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_67_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00189220008905977f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #141 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_6_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004616585560142994f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #142 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_71_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.021224617958068848f),
    AI_PACK_INTQ_ZP(12)))

/* Int quant #143 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_73_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0016428567469120026f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #144 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_77_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02339368313550949f),
    AI_PACK_INTQ_ZP(2)))

/* Int quant #145 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_79_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0037232348695397377f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #146 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_84_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0022800425067543983f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #147 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_88_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.019050028175115585f),
    AI_PACK_INTQ_ZP(-3)))

/* Int quant #148 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_90_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0023506737779825926f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #149 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_94_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.02340269647538662f),
    AI_PACK_INTQ_ZP(8)))

/* Int quant #150 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_96_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.001755942008458078f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #151 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_101_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.12065896391868591f),
    AI_PACK_INTQ_ZP(-67)))

/* Int quant #152 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_101_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0021286176051944494f),
    AI_PACK_INTQ_ZP(0)))

/* Int quant #153 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0007843137136660516f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #154 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(onnx_tf_prefix__model_conv1_Divonnx_tf_prefix__model_conv1_Constant_4D_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0019607844296842813f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #155 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(pool_100_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.08807075023651123f),
    AI_PACK_INTQ_ZP(-5)))

/* Int quant #156 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(serving_default_input0_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.01865844801068306f),
    AI_PACK_INTQ_ZP(-14)))

/**  Tensor declarations section  *********************************************/
/* Tensor #0 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_10_bias, AI_STATIC,
  0, 0x0,
  AI_SHAPE_INIT(4, 1, 60, 1, 1), AI_STRIDE_INIT(4, 4, 4, 240, 240),
  1, &conv2d_10_bias_array, NULL)

/* Tensor #1 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_10_output, AI_STATIC,
  1, 0x1,
  AI_SHAPE_INIT(4, 1, 60, 112, 112), AI_STRIDE_INIT(4, 1, 1, 60, 6720),
  1, &conv2d_10_output_array, &conv2d_10_output_array_intq)

/* Tensor #2 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_10_scratch0, AI_STATIC,
  2, 0x0,
  AI_SHAPE_INIT(4, 1, 640, 1, 1), AI_STRIDE_INIT(4, 1, 1, 640, 640),
  1, &conv2d_10_scratch0_array, NULL)

/* Tensor #3 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_10_weights, AI_STATIC,
  3, 0x1,
  AI_SHAPE_INIT(4, 10, 1, 1, 60), AI_STRIDE_INIT(4, 1, 10, 600, 600),
  1, &conv2d_10_weights_array, &conv2d_10_weights_array_intq)

/* Tensor #4 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_13_bias, AI_STATIC,
  4, 0x0,
  AI_SHAPE_INIT(4, 1, 60, 1, 1), AI_STRIDE_INIT(4, 4, 4, 240, 240),
  1, &conv2d_13_bias_array, NULL)

/* Tensor #5 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_13_output, AI_STATIC,
  5, 0x1,
  AI_SHAPE_INIT(4, 1, 60, 56, 56), AI_STRIDE_INIT(4, 1, 1, 60, 3360),
  1, &conv2d_13_output_array, &conv2d_13_output_array_intq)

/* Tensor #6 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_13_pad_before_output, AI_STATIC,
  6, 0x1,
  AI_SHAPE_INIT(4, 1, 60, 114, 114), AI_STRIDE_INIT(4, 1, 1, 60, 6840),
  1, &conv2d_13_pad_before_output_array, &conv2d_13_pad_before_output_array_intq)

/* Tensor #7 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_13_scratch0, AI_STATIC,
  7, 0x0,
  AI_SHAPE_INIT(4, 1, 2221, 1, 1), AI_STRIDE_INIT(4, 1, 1, 2221, 2221),
  1, &conv2d_13_scratch0_array, NULL)

/* Tensor #8 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_13_weights, AI_STATIC,
  8, 0x1,
  AI_SHAPE_INIT(4, 60, 3, 3, 1), AI_STRIDE_INIT(4, 1, 60, 60, 180),
  1, &conv2d_13_weights_array, &conv2d_13_weights_array_intq)

/* Tensor #9 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_14_bias, AI_STATIC,
  9, 0x0,
  AI_SHAPE_INIT(4, 1, 15, 1, 1), AI_STRIDE_INIT(4, 4, 4, 60, 60),
  1, &conv2d_14_bias_array, NULL)

/* Tensor #10 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_14_output, AI_STATIC,
  10, 0x1,
  AI_SHAPE_INIT(4, 1, 15, 56, 56), AI_STRIDE_INIT(4, 1, 1, 15, 840),
  1, &conv2d_14_output_array, &conv2d_14_output_array_intq)

/* Tensor #11 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_14_scratch0, AI_STATIC,
  11, 0x0,
  AI_SHAPE_INIT(4, 1, 390, 1, 1), AI_STRIDE_INIT(4, 1, 1, 390, 390),
  1, &conv2d_14_scratch0_array, NULL)

/* Tensor #12 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_14_weights, AI_STATIC,
  12, 0x1,
  AI_SHAPE_INIT(4, 60, 1, 1, 15), AI_STRIDE_INIT(4, 1, 60, 900, 900),
  1, &conv2d_14_weights_array, &conv2d_14_weights_array_intq)

/* Tensor #13 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_15_bias, AI_STATIC,
  13, 0x0,
  AI_SHAPE_INIT(4, 1, 90, 1, 1), AI_STRIDE_INIT(4, 4, 4, 360, 360),
  1, &conv2d_15_bias_array, NULL)

/* Tensor #14 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_15_output, AI_STATIC,
  14, 0x1,
  AI_SHAPE_INIT(4, 1, 90, 56, 56), AI_STRIDE_INIT(4, 1, 1, 90, 5040),
  1, &conv2d_15_output_array, &conv2d_15_output_array_intq)

/* Tensor #15 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_15_scratch0, AI_STATIC,
  15, 0x0,
  AI_SHAPE_INIT(4, 1, 960, 1, 1), AI_STRIDE_INIT(4, 1, 1, 960, 960),
  1, &conv2d_15_scratch0_array, NULL)

/* Tensor #16 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_15_weights, AI_STATIC,
  16, 0x1,
  AI_SHAPE_INIT(4, 15, 1, 1, 90), AI_STRIDE_INIT(4, 1, 15, 1350, 1350),
  1, &conv2d_15_weights_array, &conv2d_15_weights_array_intq)

/* Tensor #17 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_18_bias, AI_STATIC,
  17, 0x0,
  AI_SHAPE_INIT(4, 1, 90, 1, 1), AI_STRIDE_INIT(4, 4, 4, 360, 360),
  1, &conv2d_18_bias_array, NULL)

/* Tensor #18 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_18_output, AI_STATIC,
  18, 0x1,
  AI_SHAPE_INIT(4, 1, 90, 56, 56), AI_STRIDE_INIT(4, 1, 1, 90, 5040),
  1, &conv2d_18_output_array, &conv2d_18_output_array_intq)

/* Tensor #19 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_18_pad_before_output, AI_STATIC,
  19, 0x1,
  AI_SHAPE_INIT(4, 1, 90, 58, 58), AI_STRIDE_INIT(4, 1, 1, 90, 5220),
  1, &conv2d_18_pad_before_output_array, &conv2d_18_pad_before_output_array_intq)

/* Tensor #20 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_18_scratch0, AI_STATIC,
  20, 0x0,
  AI_SHAPE_INIT(4, 1, 3331, 1, 1), AI_STRIDE_INIT(4, 1, 1, 3331, 3331),
  1, &conv2d_18_scratch0_array, NULL)

/* Tensor #21 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_18_weights, AI_STATIC,
  21, 0x1,
  AI_SHAPE_INIT(4, 90, 3, 3, 1), AI_STRIDE_INIT(4, 1, 90, 90, 270),
  1, &conv2d_18_weights_array, &conv2d_18_weights_array_intq)

/* Tensor #22 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_19_bias, AI_STATIC,
  22, 0x0,
  AI_SHAPE_INIT(4, 1, 15, 1, 1), AI_STRIDE_INIT(4, 4, 4, 60, 60),
  1, &conv2d_19_bias_array, NULL)

/* Tensor #23 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_19_output, AI_STATIC,
  23, 0x1,
  AI_SHAPE_INIT(4, 1, 15, 56, 56), AI_STRIDE_INIT(4, 1, 1, 15, 840),
  1, &conv2d_19_output_array, &conv2d_19_output_array_intq)

/* Tensor #24 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_19_scratch0, AI_STATIC,
  24, 0x0,
  AI_SHAPE_INIT(4, 1, 510, 1, 1), AI_STRIDE_INIT(4, 1, 1, 510, 510),
  1, &conv2d_19_scratch0_array, NULL)

/* Tensor #25 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_19_weights, AI_STATIC,
  25, 0x1,
  AI_SHAPE_INIT(4, 90, 1, 1, 15), AI_STRIDE_INIT(4, 1, 90, 1350, 1350),
  1, &conv2d_19_weights_array, &conv2d_19_weights_array_intq)

/* Tensor #26 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_bias, AI_STATIC,
  26, 0x0,
  AI_SHAPE_INIT(4, 1, 3, 1, 1), AI_STRIDE_INIT(4, 4, 4, 12, 12),
  1, &conv2d_1_bias_array, NULL)

/* Tensor #27 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_output, AI_STATIC,
  27, 0x1,
  AI_SHAPE_INIT(4, 1, 3, 224, 224), AI_STRIDE_INIT(4, 1, 1, 3, 672),
  1, &conv2d_1_output_array, &conv2d_1_output_array_intq)

/* Tensor #28 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_scratch0, AI_STATIC,
  28, 0x0,
  AI_SHAPE_INIT(4, 1, 1512, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1512, 1512),
  1, &conv2d_1_scratch0_array, NULL)

/* Tensor #29 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_weights, AI_STATIC,
  29, 0x1,
  AI_SHAPE_INIT(4, 3, 7, 7, 3), AI_STRIDE_INIT(4, 1, 3, 9, 63),
  1, &conv2d_1_weights_array, &conv2d_1_weights_array_intq)

/* Tensor #30 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_21_bias, AI_STATIC,
  30, 0x0,
  AI_SHAPE_INIT(4, 1, 90, 1, 1), AI_STRIDE_INIT(4, 4, 4, 360, 360),
  1, &conv2d_21_bias_array, NULL)

/* Tensor #31 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_21_output, AI_STATIC,
  31, 0x1,
  AI_SHAPE_INIT(4, 1, 90, 56, 56), AI_STRIDE_INIT(4, 1, 1, 90, 5040),
  1, &conv2d_21_output_array, &conv2d_21_output_array_intq)

/* Tensor #32 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_21_scratch0, AI_STATIC,
  32, 0x0,
  AI_SHAPE_INIT(4, 1, 960, 1, 1), AI_STRIDE_INIT(4, 1, 1, 960, 960),
  1, &conv2d_21_scratch0_array, NULL)

/* Tensor #33 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_21_weights, AI_STATIC,
  33, 0x1,
  AI_SHAPE_INIT(4, 15, 1, 1, 90), AI_STRIDE_INIT(4, 1, 15, 1350, 1350),
  1, &conv2d_21_weights_array, &conv2d_21_weights_array_intq)

/* Tensor #34 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_24_bias, AI_STATIC,
  34, 0x0,
  AI_SHAPE_INIT(4, 1, 90, 1, 1), AI_STRIDE_INIT(4, 4, 4, 360, 360),
  1, &conv2d_24_bias_array, NULL)

/* Tensor #35 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_24_output, AI_STATIC,
  35, 0x1,
  AI_SHAPE_INIT(4, 1, 90, 28, 28), AI_STRIDE_INIT(4, 1, 1, 90, 2520),
  1, &conv2d_24_output_array, &conv2d_24_output_array_intq)

/* Tensor #36 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_24_pad_before_output, AI_STATIC,
  36, 0x1,
  AI_SHAPE_INIT(4, 1, 90, 58, 58), AI_STRIDE_INIT(4, 1, 1, 90, 5220),
  1, &conv2d_24_pad_before_output_array, &conv2d_24_pad_before_output_array_intq)

/* Tensor #37 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_24_scratch0, AI_STATIC,
  37, 0x0,
  AI_SHAPE_INIT(4, 1, 3331, 1, 1), AI_STRIDE_INIT(4, 1, 1, 3331, 3331),
  1, &conv2d_24_scratch0_array, NULL)

/* Tensor #38 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_24_weights, AI_STATIC,
  38, 0x1,
  AI_SHAPE_INIT(4, 90, 3, 3, 1), AI_STRIDE_INIT(4, 1, 90, 90, 270),
  1, &conv2d_24_weights_array, &conv2d_24_weights_array_intq)

/* Tensor #39 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_25_bias, AI_STATIC,
  39, 0x0,
  AI_SHAPE_INIT(4, 1, 21, 1, 1), AI_STRIDE_INIT(4, 4, 4, 84, 84),
  1, &conv2d_25_bias_array, NULL)

/* Tensor #40 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_25_output, AI_STATIC,
  40, 0x1,
  AI_SHAPE_INIT(4, 1, 21, 28, 28), AI_STRIDE_INIT(4, 1, 1, 21, 588),
  1, &conv2d_25_output_array, &conv2d_25_output_array_intq)

/* Tensor #41 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_25_scratch0, AI_STATIC,
  41, 0x0,
  AI_SHAPE_INIT(4, 1, 570, 1, 1), AI_STRIDE_INIT(4, 1, 1, 570, 570),
  1, &conv2d_25_scratch0_array, NULL)

/* Tensor #42 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_25_weights, AI_STATIC,
  42, 0x1,
  AI_SHAPE_INIT(4, 90, 1, 1, 21), AI_STRIDE_INIT(4, 1, 90, 1890, 1890),
  1, &conv2d_25_weights_array, &conv2d_25_weights_array_intq)

/* Tensor #43 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_26_bias, AI_STATIC,
  43, 0x0,
  AI_SHAPE_INIT(4, 1, 126, 1, 1), AI_STRIDE_INIT(4, 4, 4, 504, 504),
  1, &conv2d_26_bias_array, NULL)

/* Tensor #44 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_26_output, AI_STATIC,
  44, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 28, 28), AI_STRIDE_INIT(4, 1, 1, 126, 3528),
  1, &conv2d_26_output_array, &conv2d_26_output_array_intq)

/* Tensor #45 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_26_scratch0, AI_STATIC,
  45, 0x0,
  AI_SHAPE_INIT(4, 1, 1344, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1344, 1344),
  1, &conv2d_26_scratch0_array, NULL)

/* Tensor #46 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_26_weights, AI_STATIC,
  46, 0x1,
  AI_SHAPE_INIT(4, 21, 1, 1, 126), AI_STRIDE_INIT(4, 1, 21, 2646, 2646),
  1, &conv2d_26_weights_array, &conv2d_26_weights_array_intq)

/* Tensor #47 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_29_bias, AI_STATIC,
  47, 0x0,
  AI_SHAPE_INIT(4, 1, 126, 1, 1), AI_STRIDE_INIT(4, 4, 4, 504, 504),
  1, &conv2d_29_bias_array, NULL)

/* Tensor #48 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_29_output, AI_STATIC,
  48, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 28, 28), AI_STRIDE_INIT(4, 1, 1, 126, 3528),
  1, &conv2d_29_output_array, &conv2d_29_output_array_intq)

/* Tensor #49 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_29_pad_before_output, AI_STATIC,
  49, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 30, 30), AI_STRIDE_INIT(4, 1, 1, 126, 3780),
  1, &conv2d_29_pad_before_output_array, &conv2d_29_pad_before_output_array_intq)

/* Tensor #50 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_29_scratch0, AI_STATIC,
  50, 0x0,
  AI_SHAPE_INIT(4, 1, 4663, 1, 1), AI_STRIDE_INIT(4, 1, 1, 4663, 4663),
  1, &conv2d_29_scratch0_array, NULL)

/* Tensor #51 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_29_weights, AI_STATIC,
  51, 0x1,
  AI_SHAPE_INIT(4, 126, 3, 3, 1), AI_STRIDE_INIT(4, 1, 126, 126, 378),
  1, &conv2d_29_weights_array, &conv2d_29_weights_array_intq)

/* Tensor #52 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_30_bias, AI_STATIC,
  52, 0x0,
  AI_SHAPE_INIT(4, 1, 21, 1, 1), AI_STRIDE_INIT(4, 4, 4, 84, 84),
  1, &conv2d_30_bias_array, NULL)

/* Tensor #53 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_30_output, AI_STATIC,
  53, 0x1,
  AI_SHAPE_INIT(4, 1, 21, 28, 28), AI_STRIDE_INIT(4, 1, 1, 21, 588),
  1, &conv2d_30_output_array, &conv2d_30_output_array_intq)

/* Tensor #54 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_30_scratch0, AI_STATIC,
  54, 0x0,
  AI_SHAPE_INIT(4, 1, 714, 1, 1), AI_STRIDE_INIT(4, 1, 1, 714, 714),
  1, &conv2d_30_scratch0_array, NULL)

/* Tensor #55 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_30_weights, AI_STATIC,
  55, 0x1,
  AI_SHAPE_INIT(4, 126, 1, 1, 21), AI_STRIDE_INIT(4, 1, 126, 2646, 2646),
  1, &conv2d_30_weights_array, &conv2d_30_weights_array_intq)

/* Tensor #56 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_32_bias, AI_STATIC,
  56, 0x0,
  AI_SHAPE_INIT(4, 1, 126, 1, 1), AI_STRIDE_INIT(4, 4, 4, 504, 504),
  1, &conv2d_32_bias_array, NULL)

/* Tensor #57 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_32_output, AI_STATIC,
  57, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 28, 28), AI_STRIDE_INIT(4, 1, 1, 126, 3528),
  1, &conv2d_32_output_array, &conv2d_32_output_array_intq)

/* Tensor #58 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_32_scratch0, AI_STATIC,
  58, 0x0,
  AI_SHAPE_INIT(4, 1, 1344, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1344, 1344),
  1, &conv2d_32_scratch0_array, NULL)

/* Tensor #59 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_32_weights, AI_STATIC,
  59, 0x1,
  AI_SHAPE_INIT(4, 21, 1, 1, 126), AI_STRIDE_INIT(4, 1, 21, 2646, 2646),
  1, &conv2d_32_weights_array, &conv2d_32_weights_array_intq)

/* Tensor #60 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_35_bias, AI_STATIC,
  60, 0x0,
  AI_SHAPE_INIT(4, 1, 126, 1, 1), AI_STRIDE_INIT(4, 4, 4, 504, 504),
  1, &conv2d_35_bias_array, NULL)

/* Tensor #61 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_35_output, AI_STATIC,
  61, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 28, 28), AI_STRIDE_INIT(4, 1, 1, 126, 3528),
  1, &conv2d_35_output_array, &conv2d_35_output_array_intq)

/* Tensor #62 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_35_pad_before_output, AI_STATIC,
  62, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 30, 30), AI_STRIDE_INIT(4, 1, 1, 126, 3780),
  1, &conv2d_35_pad_before_output_array, &conv2d_35_pad_before_output_array_intq)

/* Tensor #63 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_35_scratch0, AI_STATIC,
  63, 0x0,
  AI_SHAPE_INIT(4, 1, 4663, 1, 1), AI_STRIDE_INIT(4, 1, 1, 4663, 4663),
  1, &conv2d_35_scratch0_array, NULL)

/* Tensor #64 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_35_weights, AI_STATIC,
  64, 0x1,
  AI_SHAPE_INIT(4, 126, 3, 3, 1), AI_STRIDE_INIT(4, 1, 126, 126, 378),
  1, &conv2d_35_weights_array, &conv2d_35_weights_array_intq)

/* Tensor #65 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_36_bias, AI_STATIC,
  65, 0x0,
  AI_SHAPE_INIT(4, 1, 21, 1, 1), AI_STRIDE_INIT(4, 4, 4, 84, 84),
  1, &conv2d_36_bias_array, NULL)

/* Tensor #66 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_36_output, AI_STATIC,
  66, 0x1,
  AI_SHAPE_INIT(4, 1, 21, 28, 28), AI_STRIDE_INIT(4, 1, 1, 21, 588),
  1, &conv2d_36_output_array, &conv2d_36_output_array_intq)

/* Tensor #67 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_36_scratch0, AI_STATIC,
  67, 0x0,
  AI_SHAPE_INIT(4, 1, 714, 1, 1), AI_STRIDE_INIT(4, 1, 1, 714, 714),
  1, &conv2d_36_scratch0_array, NULL)

/* Tensor #68 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_36_weights, AI_STATIC,
  68, 0x1,
  AI_SHAPE_INIT(4, 126, 1, 1, 21), AI_STRIDE_INIT(4, 1, 126, 2646, 2646),
  1, &conv2d_36_weights_array, &conv2d_36_weights_array_intq)

/* Tensor #69 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_38_bias, AI_STATIC,
  69, 0x0,
  AI_SHAPE_INIT(4, 1, 126, 1, 1), AI_STRIDE_INIT(4, 4, 4, 504, 504),
  1, &conv2d_38_bias_array, NULL)

/* Tensor #70 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_38_output, AI_STATIC,
  70, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 28, 28), AI_STRIDE_INIT(4, 1, 1, 126, 3528),
  1, &conv2d_38_output_array, &conv2d_38_output_array_intq)

/* Tensor #71 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_38_scratch0, AI_STATIC,
  71, 0x0,
  AI_SHAPE_INIT(4, 1, 1344, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1344, 1344),
  1, &conv2d_38_scratch0_array, NULL)

/* Tensor #72 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_38_weights, AI_STATIC,
  72, 0x1,
  AI_SHAPE_INIT(4, 21, 1, 1, 126), AI_STRIDE_INIT(4, 1, 21, 2646, 2646),
  1, &conv2d_38_weights_array, &conv2d_38_weights_array_intq)

/* Tensor #73 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_41_bias, AI_STATIC,
  73, 0x0,
  AI_SHAPE_INIT(4, 1, 126, 1, 1), AI_STRIDE_INIT(4, 4, 4, 504, 504),
  1, &conv2d_41_bias_array, NULL)

/* Tensor #74 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_41_output, AI_STATIC,
  74, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 14, 14), AI_STRIDE_INIT(4, 1, 1, 126, 1764),
  1, &conv2d_41_output_array, &conv2d_41_output_array_intq)

/* Tensor #75 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_41_pad_before_output, AI_STATIC,
  75, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 30, 30), AI_STRIDE_INIT(4, 1, 1, 126, 3780),
  1, &conv2d_41_pad_before_output_array, &conv2d_41_pad_before_output_array_intq)

/* Tensor #76 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_41_scratch0, AI_STATIC,
  76, 0x0,
  AI_SHAPE_INIT(4, 1, 4663, 1, 1), AI_STRIDE_INIT(4, 1, 1, 4663, 4663),
  1, &conv2d_41_scratch0_array, NULL)

/* Tensor #77 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_41_weights, AI_STATIC,
  77, 0x1,
  AI_SHAPE_INIT(4, 126, 3, 3, 1), AI_STRIDE_INIT(4, 1, 126, 126, 378),
  1, &conv2d_41_weights_array, &conv2d_41_weights_array_intq)

/* Tensor #78 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_42_bias, AI_STATIC,
  78, 0x0,
  AI_SHAPE_INIT(4, 1, 42, 1, 1), AI_STRIDE_INIT(4, 4, 4, 168, 168),
  1, &conv2d_42_bias_array, NULL)

/* Tensor #79 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_42_output, AI_STATIC,
  79, 0x1,
  AI_SHAPE_INIT(4, 1, 42, 14, 14), AI_STRIDE_INIT(4, 1, 1, 42, 588),
  1, &conv2d_42_output_array, &conv2d_42_output_array_intq)

/* Tensor #80 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_42_scratch0, AI_STATIC,
  80, 0x0,
  AI_SHAPE_INIT(4, 1, 924, 1, 1), AI_STRIDE_INIT(4, 1, 1, 924, 924),
  1, &conv2d_42_scratch0_array, NULL)

/* Tensor #81 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_42_weights, AI_STATIC,
  81, 0x1,
  AI_SHAPE_INIT(4, 126, 1, 1, 42), AI_STRIDE_INIT(4, 1, 126, 5292, 5292),
  1, &conv2d_42_weights_array, &conv2d_42_weights_array_intq)

/* Tensor #82 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_43_bias, AI_STATIC,
  82, 0x0,
  AI_SHAPE_INIT(4, 1, 252, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1008, 1008),
  1, &conv2d_43_bias_array, NULL)

/* Tensor #83 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_43_output, AI_STATIC,
  83, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &conv2d_43_output_array, &conv2d_43_output_array_intq)

/* Tensor #84 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_43_scratch0, AI_STATIC,
  84, 0x0,
  AI_SHAPE_INIT(4, 1, 2688, 1, 1), AI_STRIDE_INIT(4, 1, 1, 2688, 2688),
  1, &conv2d_43_scratch0_array, NULL)

/* Tensor #85 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_43_weights, AI_STATIC,
  85, 0x1,
  AI_SHAPE_INIT(4, 42, 1, 1, 252), AI_STRIDE_INIT(4, 1, 42, 10584, 10584),
  1, &conv2d_43_weights_array, &conv2d_43_weights_array_intq)

/* Tensor #86 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_46_bias, AI_STATIC,
  86, 0x0,
  AI_SHAPE_INIT(4, 1, 252, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1008, 1008),
  1, &conv2d_46_bias_array, NULL)

/* Tensor #87 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_46_output, AI_STATIC,
  87, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &conv2d_46_output_array, &conv2d_46_output_array_intq)

/* Tensor #88 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_46_pad_before_output, AI_STATIC,
  88, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 16, 16), AI_STRIDE_INIT(4, 1, 1, 252, 4032),
  1, &conv2d_46_pad_before_output_array, &conv2d_46_pad_before_output_array_intq)

/* Tensor #89 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_46_scratch0, AI_STATIC,
  89, 0x0,
  AI_SHAPE_INIT(4, 1, 9325, 1, 1), AI_STRIDE_INIT(4, 1, 1, 9325, 9325),
  1, &conv2d_46_scratch0_array, NULL)

/* Tensor #90 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_46_weights, AI_STATIC,
  90, 0x1,
  AI_SHAPE_INIT(4, 252, 3, 3, 1), AI_STRIDE_INIT(4, 1, 252, 252, 756),
  1, &conv2d_46_weights_array, &conv2d_46_weights_array_intq)

/* Tensor #91 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_47_bias, AI_STATIC,
  91, 0x0,
  AI_SHAPE_INIT(4, 1, 42, 1, 1), AI_STRIDE_INIT(4, 4, 4, 168, 168),
  1, &conv2d_47_bias_array, NULL)

/* Tensor #92 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_47_output, AI_STATIC,
  92, 0x1,
  AI_SHAPE_INIT(4, 1, 42, 14, 14), AI_STRIDE_INIT(4, 1, 1, 42, 588),
  1, &conv2d_47_output_array, &conv2d_47_output_array_intq)

/* Tensor #93 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_47_scratch0, AI_STATIC,
  93, 0x0,
  AI_SHAPE_INIT(4, 1, 1428, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1428, 1428),
  1, &conv2d_47_scratch0_array, NULL)

/* Tensor #94 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_47_weights, AI_STATIC,
  94, 0x1,
  AI_SHAPE_INIT(4, 252, 1, 1, 42), AI_STRIDE_INIT(4, 1, 252, 10584, 10584),
  1, &conv2d_47_weights_array, &conv2d_47_weights_array_intq)

/* Tensor #95 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_49_bias, AI_STATIC,
  95, 0x0,
  AI_SHAPE_INIT(4, 1, 252, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1008, 1008),
  1, &conv2d_49_bias_array, NULL)

/* Tensor #96 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_49_output, AI_STATIC,
  96, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &conv2d_49_output_array, &conv2d_49_output_array_intq)

/* Tensor #97 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_49_scratch0, AI_STATIC,
  97, 0x0,
  AI_SHAPE_INIT(4, 1, 2688, 1, 1), AI_STRIDE_INIT(4, 1, 1, 2688, 2688),
  1, &conv2d_49_scratch0_array, NULL)

/* Tensor #98 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_49_weights, AI_STATIC,
  98, 0x1,
  AI_SHAPE_INIT(4, 42, 1, 1, 252), AI_STRIDE_INIT(4, 1, 42, 10584, 10584),
  1, &conv2d_49_weights_array, &conv2d_49_weights_array_intq)

/* Tensor #99 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_4_bias, AI_STATIC,
  99, 0x0,
  AI_SHAPE_INIT(4, 1, 21, 1, 1), AI_STRIDE_INIT(4, 4, 4, 84, 84),
  1, &conv2d_4_bias_array, NULL)

/* Tensor #100 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_4_output, AI_STATIC,
  100, 0x1,
  AI_SHAPE_INIT(4, 1, 21, 112, 112), AI_STRIDE_INIT(4, 1, 1, 21, 2352),
  1, &conv2d_4_output_array, &conv2d_4_output_array_intq)

/* Tensor #101 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_4_scratch0, AI_STATIC,
  101, 0x0,
  AI_SHAPE_INIT(4, 1, 1536, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1536, 1536),
  1, &conv2d_4_scratch0_array, NULL)

/* Tensor #102 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_4_weights, AI_STATIC,
  102, 0x1,
  AI_SHAPE_INIT(4, 3, 3, 3, 21), AI_STRIDE_INIT(4, 1, 3, 63, 189),
  1, &conv2d_4_weights_array, &conv2d_4_weights_array_intq)

/* Tensor #103 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_52_bias, AI_STATIC,
  103, 0x0,
  AI_SHAPE_INIT(4, 1, 252, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1008, 1008),
  1, &conv2d_52_bias_array, NULL)

/* Tensor #104 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_52_output, AI_STATIC,
  104, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &conv2d_52_output_array, &conv2d_52_output_array_intq)

/* Tensor #105 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_52_pad_before_output, AI_STATIC,
  105, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 16, 16), AI_STRIDE_INIT(4, 1, 1, 252, 4032),
  1, &conv2d_52_pad_before_output_array, &conv2d_52_pad_before_output_array_intq)

/* Tensor #106 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_52_scratch0, AI_STATIC,
  106, 0x0,
  AI_SHAPE_INIT(4, 1, 9325, 1, 1), AI_STRIDE_INIT(4, 1, 1, 9325, 9325),
  1, &conv2d_52_scratch0_array, NULL)

/* Tensor #107 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_52_weights, AI_STATIC,
  107, 0x1,
  AI_SHAPE_INIT(4, 252, 3, 3, 1), AI_STRIDE_INIT(4, 1, 252, 252, 756),
  1, &conv2d_52_weights_array, &conv2d_52_weights_array_intq)

/* Tensor #108 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_53_bias, AI_STATIC,
  108, 0x0,
  AI_SHAPE_INIT(4, 1, 42, 1, 1), AI_STRIDE_INIT(4, 4, 4, 168, 168),
  1, &conv2d_53_bias_array, NULL)

/* Tensor #109 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_53_output, AI_STATIC,
  109, 0x1,
  AI_SHAPE_INIT(4, 1, 42, 14, 14), AI_STRIDE_INIT(4, 1, 1, 42, 588),
  1, &conv2d_53_output_array, &conv2d_53_output_array_intq)

/* Tensor #110 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_53_scratch0, AI_STATIC,
  110, 0x0,
  AI_SHAPE_INIT(4, 1, 1428, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1428, 1428),
  1, &conv2d_53_scratch0_array, NULL)

/* Tensor #111 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_53_weights, AI_STATIC,
  111, 0x1,
  AI_SHAPE_INIT(4, 252, 1, 1, 42), AI_STRIDE_INIT(4, 1, 252, 10584, 10584),
  1, &conv2d_53_weights_array, &conv2d_53_weights_array_intq)

/* Tensor #112 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_55_bias, AI_STATIC,
  112, 0x0,
  AI_SHAPE_INIT(4, 1, 252, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1008, 1008),
  1, &conv2d_55_bias_array, NULL)

/* Tensor #113 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_55_output, AI_STATIC,
  113, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &conv2d_55_output_array, &conv2d_55_output_array_intq)

/* Tensor #114 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_55_scratch0, AI_STATIC,
  114, 0x0,
  AI_SHAPE_INIT(4, 1, 2688, 1, 1), AI_STRIDE_INIT(4, 1, 1, 2688, 2688),
  1, &conv2d_55_scratch0_array, NULL)

/* Tensor #115 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_55_weights, AI_STATIC,
  115, 0x1,
  AI_SHAPE_INIT(4, 42, 1, 1, 252), AI_STRIDE_INIT(4, 1, 42, 10584, 10584),
  1, &conv2d_55_weights_array, &conv2d_55_weights_array_intq)

/* Tensor #116 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_58_bias, AI_STATIC,
  116, 0x0,
  AI_SHAPE_INIT(4, 1, 252, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1008, 1008),
  1, &conv2d_58_bias_array, NULL)

/* Tensor #117 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_58_output, AI_STATIC,
  117, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &conv2d_58_output_array, &conv2d_58_output_array_intq)

/* Tensor #118 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_58_pad_before_output, AI_STATIC,
  118, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 16, 16), AI_STRIDE_INIT(4, 1, 1, 252, 4032),
  1, &conv2d_58_pad_before_output_array, &conv2d_58_pad_before_output_array_intq)

/* Tensor #119 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_58_scratch0, AI_STATIC,
  119, 0x0,
  AI_SHAPE_INIT(4, 1, 9325, 1, 1), AI_STRIDE_INIT(4, 1, 1, 9325, 9325),
  1, &conv2d_58_scratch0_array, NULL)

/* Tensor #120 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_58_weights, AI_STATIC,
  120, 0x1,
  AI_SHAPE_INIT(4, 252, 3, 3, 1), AI_STRIDE_INIT(4, 1, 252, 252, 756),
  1, &conv2d_58_weights_array, &conv2d_58_weights_array_intq)

/* Tensor #121 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_59_bias, AI_STATIC,
  121, 0x0,
  AI_SHAPE_INIT(4, 1, 42, 1, 1), AI_STRIDE_INIT(4, 4, 4, 168, 168),
  1, &conv2d_59_bias_array, NULL)

/* Tensor #122 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_59_output, AI_STATIC,
  122, 0x1,
  AI_SHAPE_INIT(4, 1, 42, 14, 14), AI_STRIDE_INIT(4, 1, 1, 42, 588),
  1, &conv2d_59_output_array, &conv2d_59_output_array_intq)

/* Tensor #123 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_59_scratch0, AI_STATIC,
  123, 0x0,
  AI_SHAPE_INIT(4, 1, 1428, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1428, 1428),
  1, &conv2d_59_scratch0_array, NULL)

/* Tensor #124 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_59_weights, AI_STATIC,
  124, 0x1,
  AI_SHAPE_INIT(4, 252, 1, 1, 42), AI_STRIDE_INIT(4, 1, 252, 10584, 10584),
  1, &conv2d_59_weights_array, &conv2d_59_weights_array_intq)

/* Tensor #125 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_5_bias, AI_STATIC,
  125, 0x0,
  AI_SHAPE_INIT(4, 1, 21, 1, 1), AI_STRIDE_INIT(4, 4, 4, 84, 84),
  1, &conv2d_5_bias_array, NULL)

/* Tensor #126 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_5_output, AI_STATIC,
  126, 0x1,
  AI_SHAPE_INIT(4, 1, 21, 112, 112), AI_STRIDE_INIT(4, 1, 1, 21, 2352),
  1, &conv2d_5_output_array, &conv2d_5_output_array_intq)

/* Tensor #127 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_5_scratch0, AI_STATIC,
  127, 0x0,
  AI_SHAPE_INIT(4, 1, 294, 1, 1), AI_STRIDE_INIT(4, 1, 1, 294, 294),
  1, &conv2d_5_scratch0_array, NULL)

/* Tensor #128 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_5_weights, AI_STATIC,
  128, 0x1,
  AI_SHAPE_INIT(4, 21, 1, 1, 21), AI_STRIDE_INIT(4, 1, 21, 441, 441),
  1, &conv2d_5_weights_array, &conv2d_5_weights_array_intq)

/* Tensor #129 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_61_bias, AI_STATIC,
  129, 0x0,
  AI_SHAPE_INIT(4, 1, 252, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1008, 1008),
  1, &conv2d_61_bias_array, NULL)

/* Tensor #130 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_61_output, AI_STATIC,
  130, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &conv2d_61_output_array, &conv2d_61_output_array_intq)

/* Tensor #131 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_61_scratch0, AI_STATIC,
  131, 0x0,
  AI_SHAPE_INIT(4, 1, 2688, 1, 1), AI_STRIDE_INIT(4, 1, 1, 2688, 2688),
  1, &conv2d_61_scratch0_array, NULL)

/* Tensor #132 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_61_weights, AI_STATIC,
  132, 0x1,
  AI_SHAPE_INIT(4, 42, 1, 1, 252), AI_STRIDE_INIT(4, 1, 42, 10584, 10584),
  1, &conv2d_61_weights_array, &conv2d_61_weights_array_intq)

/* Tensor #133 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_64_bias, AI_STATIC,
  133, 0x0,
  AI_SHAPE_INIT(4, 1, 252, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1008, 1008),
  1, &conv2d_64_bias_array, NULL)

/* Tensor #134 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_64_output, AI_STATIC,
  134, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &conv2d_64_output_array, &conv2d_64_output_array_intq)

/* Tensor #135 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_64_pad_before_output, AI_STATIC,
  135, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 16, 16), AI_STRIDE_INIT(4, 1, 1, 252, 4032),
  1, &conv2d_64_pad_before_output_array, &conv2d_64_pad_before_output_array_intq)

/* Tensor #136 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_64_scratch0, AI_STATIC,
  136, 0x0,
  AI_SHAPE_INIT(4, 1, 9325, 1, 1), AI_STRIDE_INIT(4, 1, 1, 9325, 9325),
  1, &conv2d_64_scratch0_array, NULL)

/* Tensor #137 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_64_weights, AI_STATIC,
  137, 0x1,
  AI_SHAPE_INIT(4, 252, 3, 3, 1), AI_STRIDE_INIT(4, 1, 252, 252, 756),
  1, &conv2d_64_weights_array, &conv2d_64_weights_array_intq)

/* Tensor #138 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_65_bias, AI_STATIC,
  138, 0x0,
  AI_SHAPE_INIT(4, 1, 63, 1, 1), AI_STRIDE_INIT(4, 4, 4, 252, 252),
  1, &conv2d_65_bias_array, NULL)

/* Tensor #139 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_65_output, AI_STATIC,
  139, 0x1,
  AI_SHAPE_INIT(4, 1, 63, 14, 14), AI_STRIDE_INIT(4, 1, 1, 63, 882),
  1, &conv2d_65_output_array, &conv2d_65_output_array_intq)

/* Tensor #140 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_65_scratch0, AI_STATIC,
  140, 0x0,
  AI_SHAPE_INIT(4, 1, 1638, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1638, 1638),
  1, &conv2d_65_scratch0_array, NULL)

/* Tensor #141 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_65_weights, AI_STATIC,
  141, 0x1,
  AI_SHAPE_INIT(4, 252, 1, 1, 63), AI_STRIDE_INIT(4, 1, 252, 15876, 15876),
  1, &conv2d_65_weights_array, &conv2d_65_weights_array_intq)

/* Tensor #142 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_66_bias, AI_STATIC,
  142, 0x0,
  AI_SHAPE_INIT(4, 1, 378, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1512, 1512),
  1, &conv2d_66_bias_array, NULL)

/* Tensor #143 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_66_output, AI_STATIC,
  143, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 14, 14), AI_STRIDE_INIT(4, 1, 1, 378, 5292),
  1, &conv2d_66_output_array, &conv2d_66_output_array_intq)

/* Tensor #144 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_66_scratch0, AI_STATIC,
  144, 0x0,
  AI_SHAPE_INIT(4, 1, 4032, 1, 1), AI_STRIDE_INIT(4, 1, 1, 4032, 4032),
  1, &conv2d_66_scratch0_array, NULL)

/* Tensor #145 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_66_weights, AI_STATIC,
  145, 0x1,
  AI_SHAPE_INIT(4, 63, 1, 1, 378), AI_STRIDE_INIT(4, 1, 63, 23814, 23814),
  1, &conv2d_66_weights_array, &conv2d_66_weights_array_intq)

/* Tensor #146 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_69_bias, AI_STATIC,
  146, 0x0,
  AI_SHAPE_INIT(4, 1, 378, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1512, 1512),
  1, &conv2d_69_bias_array, NULL)

/* Tensor #147 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_69_output, AI_STATIC,
  147, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 14, 14), AI_STRIDE_INIT(4, 1, 1, 378, 5292),
  1, &conv2d_69_output_array, &conv2d_69_output_array_intq)

/* Tensor #148 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_69_pad_before_output, AI_STATIC,
  148, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 16, 16), AI_STRIDE_INIT(4, 1, 1, 378, 6048),
  1, &conv2d_69_pad_before_output_array, &conv2d_69_pad_before_output_array_intq)

/* Tensor #149 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_69_scratch0, AI_STATIC,
  149, 0x0,
  AI_SHAPE_INIT(4, 1, 13987, 1, 1), AI_STRIDE_INIT(4, 1, 1, 13987, 13987),
  1, &conv2d_69_scratch0_array, NULL)

/* Tensor #150 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_69_weights, AI_STATIC,
  150, 0x1,
  AI_SHAPE_INIT(4, 378, 3, 3, 1), AI_STRIDE_INIT(4, 1, 378, 378, 1134),
  1, &conv2d_69_weights_array, &conv2d_69_weights_array_intq)

/* Tensor #151 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_70_bias, AI_STATIC,
  151, 0x0,
  AI_SHAPE_INIT(4, 1, 63, 1, 1), AI_STRIDE_INIT(4, 4, 4, 252, 252),
  1, &conv2d_70_bias_array, NULL)

/* Tensor #152 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_70_output, AI_STATIC,
  152, 0x1,
  AI_SHAPE_INIT(4, 1, 63, 14, 14), AI_STRIDE_INIT(4, 1, 1, 63, 882),
  1, &conv2d_70_output_array, &conv2d_70_output_array_intq)

/* Tensor #153 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_70_scratch0, AI_STATIC,
  153, 0x0,
  AI_SHAPE_INIT(4, 1, 2142, 1, 1), AI_STRIDE_INIT(4, 1, 1, 2142, 2142),
  1, &conv2d_70_scratch0_array, NULL)

/* Tensor #154 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_70_weights, AI_STATIC,
  154, 0x1,
  AI_SHAPE_INIT(4, 378, 1, 1, 63), AI_STRIDE_INIT(4, 1, 378, 23814, 23814),
  1, &conv2d_70_weights_array, &conv2d_70_weights_array_intq)

/* Tensor #155 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_72_bias, AI_STATIC,
  155, 0x0,
  AI_SHAPE_INIT(4, 1, 378, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1512, 1512),
  1, &conv2d_72_bias_array, NULL)

/* Tensor #156 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_72_output, AI_STATIC,
  156, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 14, 14), AI_STRIDE_INIT(4, 1, 1, 378, 5292),
  1, &conv2d_72_output_array, &conv2d_72_output_array_intq)

/* Tensor #157 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_72_scratch0, AI_STATIC,
  157, 0x0,
  AI_SHAPE_INIT(4, 1, 4032, 1, 1), AI_STRIDE_INIT(4, 1, 1, 4032, 4032),
  1, &conv2d_72_scratch0_array, NULL)

/* Tensor #158 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_72_weights, AI_STATIC,
  158, 0x1,
  AI_SHAPE_INIT(4, 63, 1, 1, 378), AI_STRIDE_INIT(4, 1, 63, 23814, 23814),
  1, &conv2d_72_weights_array, &conv2d_72_weights_array_intq)

/* Tensor #159 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_75_bias, AI_STATIC,
  159, 0x0,
  AI_SHAPE_INIT(4, 1, 378, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1512, 1512),
  1, &conv2d_75_bias_array, NULL)

/* Tensor #160 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_75_output, AI_STATIC,
  160, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 14, 14), AI_STRIDE_INIT(4, 1, 1, 378, 5292),
  1, &conv2d_75_output_array, &conv2d_75_output_array_intq)

/* Tensor #161 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_75_pad_before_output, AI_STATIC,
  161, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 16, 16), AI_STRIDE_INIT(4, 1, 1, 378, 6048),
  1, &conv2d_75_pad_before_output_array, &conv2d_75_pad_before_output_array_intq)

/* Tensor #162 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_75_scratch0, AI_STATIC,
  162, 0x0,
  AI_SHAPE_INIT(4, 1, 13987, 1, 1), AI_STRIDE_INIT(4, 1, 1, 13987, 13987),
  1, &conv2d_75_scratch0_array, NULL)

/* Tensor #163 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_75_weights, AI_STATIC,
  163, 0x1,
  AI_SHAPE_INIT(4, 378, 3, 3, 1), AI_STRIDE_INIT(4, 1, 378, 378, 1134),
  1, &conv2d_75_weights_array, &conv2d_75_weights_array_intq)

/* Tensor #164 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_76_bias, AI_STATIC,
  164, 0x0,
  AI_SHAPE_INIT(4, 1, 63, 1, 1), AI_STRIDE_INIT(4, 4, 4, 252, 252),
  1, &conv2d_76_bias_array, NULL)

/* Tensor #165 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_76_output, AI_STATIC,
  165, 0x1,
  AI_SHAPE_INIT(4, 1, 63, 14, 14), AI_STRIDE_INIT(4, 1, 1, 63, 882),
  1, &conv2d_76_output_array, &conv2d_76_output_array_intq)

/* Tensor #166 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_76_scratch0, AI_STATIC,
  166, 0x0,
  AI_SHAPE_INIT(4, 1, 2142, 1, 1), AI_STRIDE_INIT(4, 1, 1, 2142, 2142),
  1, &conv2d_76_scratch0_array, NULL)

/* Tensor #167 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_76_weights, AI_STATIC,
  167, 0x1,
  AI_SHAPE_INIT(4, 378, 1, 1, 63), AI_STRIDE_INIT(4, 1, 378, 23814, 23814),
  1, &conv2d_76_weights_array, &conv2d_76_weights_array_intq)

/* Tensor #168 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_78_bias, AI_STATIC,
  168, 0x0,
  AI_SHAPE_INIT(4, 1, 378, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1512, 1512),
  1, &conv2d_78_bias_array, NULL)

/* Tensor #169 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_78_output, AI_STATIC,
  169, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 14, 14), AI_STRIDE_INIT(4, 1, 1, 378, 5292),
  1, &conv2d_78_output_array, &conv2d_78_output_array_intq)

/* Tensor #170 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_78_scratch0, AI_STATIC,
  170, 0x0,
  AI_SHAPE_INIT(4, 1, 4032, 1, 1), AI_STRIDE_INIT(4, 1, 1, 4032, 4032),
  1, &conv2d_78_scratch0_array, NULL)

/* Tensor #171 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_78_weights, AI_STATIC,
  171, 0x1,
  AI_SHAPE_INIT(4, 63, 1, 1, 378), AI_STRIDE_INIT(4, 1, 63, 23814, 23814),
  1, &conv2d_78_weights_array, &conv2d_78_weights_array_intq)

/* Tensor #172 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_81_bias, AI_STATIC,
  172, 0x0,
  AI_SHAPE_INIT(4, 1, 378, 1, 1), AI_STRIDE_INIT(4, 4, 4, 1512, 1512),
  1, &conv2d_81_bias_array, NULL)

/* Tensor #173 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_81_output, AI_STATIC,
  173, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 7, 7), AI_STRIDE_INIT(4, 1, 1, 378, 2646),
  1, &conv2d_81_output_array, &conv2d_81_output_array_intq)

/* Tensor #174 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_81_pad_before_output, AI_STATIC,
  174, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 16, 16), AI_STRIDE_INIT(4, 1, 1, 378, 6048),
  1, &conv2d_81_pad_before_output_array, &conv2d_81_pad_before_output_array_intq)

/* Tensor #175 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_81_scratch0, AI_STATIC,
  175, 0x0,
  AI_SHAPE_INIT(4, 1, 13987, 1, 1), AI_STRIDE_INIT(4, 1, 1, 13987, 13987),
  1, &conv2d_81_scratch0_array, NULL)

/* Tensor #176 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_81_weights, AI_STATIC,
  176, 0x1,
  AI_SHAPE_INIT(4, 378, 3, 3, 1), AI_STRIDE_INIT(4, 1, 378, 378, 1134),
  1, &conv2d_81_weights_array, &conv2d_81_weights_array_intq)

/* Tensor #177 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_82_bias, AI_STATIC,
  177, 0x0,
  AI_SHAPE_INIT(4, 1, 105, 1, 1), AI_STRIDE_INIT(4, 4, 4, 420, 420),
  1, &conv2d_82_bias_array, NULL)

/* Tensor #178 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_82_output, AI_STATIC,
  178, 0x1,
  AI_SHAPE_INIT(4, 1, 105, 7, 7), AI_STRIDE_INIT(4, 1, 1, 105, 735),
  1, &conv2d_82_output_array, &conv2d_82_output_array_intq)

/* Tensor #179 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_82_scratch0, AI_STATIC,
  179, 0x0,
  AI_SHAPE_INIT(4, 1, 2562, 1, 1), AI_STRIDE_INIT(4, 1, 1, 2562, 2562),
  1, &conv2d_82_scratch0_array, NULL)

/* Tensor #180 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_82_weights, AI_STATIC,
  180, 0x1,
  AI_SHAPE_INIT(4, 378, 1, 1, 105), AI_STRIDE_INIT(4, 1, 378, 39690, 39690),
  1, &conv2d_82_weights_array, &conv2d_82_weights_array_intq)

/* Tensor #181 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_83_bias, AI_STATIC,
  181, 0x0,
  AI_SHAPE_INIT(4, 1, 630, 1, 1), AI_STRIDE_INIT(4, 4, 4, 2520, 2520),
  1, &conv2d_83_bias_array, NULL)

/* Tensor #182 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_83_output, AI_STATIC,
  182, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 7, 7), AI_STRIDE_INIT(4, 1, 1, 630, 4410),
  1, &conv2d_83_output_array, &conv2d_83_output_array_intq)

/* Tensor #183 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_83_scratch0, AI_STATIC,
  183, 0x0,
  AI_SHAPE_INIT(4, 1, 6720, 1, 1), AI_STRIDE_INIT(4, 1, 1, 6720, 6720),
  1, &conv2d_83_scratch0_array, NULL)

/* Tensor #184 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_83_weights, AI_STATIC,
  184, 0x1,
  AI_SHAPE_INIT(4, 105, 1, 1, 630), AI_STRIDE_INIT(4, 1, 105, 66150, 66150),
  1, &conv2d_83_weights_array, &conv2d_83_weights_array_intq)

/* Tensor #185 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_86_bias, AI_STATIC,
  185, 0x0,
  AI_SHAPE_INIT(4, 1, 630, 1, 1), AI_STRIDE_INIT(4, 4, 4, 2520, 2520),
  1, &conv2d_86_bias_array, NULL)

/* Tensor #186 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_86_output, AI_STATIC,
  186, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 7, 7), AI_STRIDE_INIT(4, 1, 1, 630, 4410),
  1, &conv2d_86_output_array, &conv2d_86_output_array_intq)

/* Tensor #187 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_86_pad_before_output, AI_STATIC,
  187, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 9, 9), AI_STRIDE_INIT(4, 1, 1, 630, 5670),
  1, &conv2d_86_pad_before_output_array, &conv2d_86_pad_before_output_array_intq)

/* Tensor #188 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_86_scratch0, AI_STATIC,
  188, 0x0,
  AI_SHAPE_INIT(4, 1, 23311, 1, 1), AI_STRIDE_INIT(4, 1, 1, 23311, 23311),
  1, &conv2d_86_scratch0_array, NULL)

/* Tensor #189 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_86_weights, AI_STATIC,
  189, 0x1,
  AI_SHAPE_INIT(4, 630, 3, 3, 1), AI_STRIDE_INIT(4, 1, 630, 630, 1890),
  1, &conv2d_86_weights_array, &conv2d_86_weights_array_intq)

/* Tensor #190 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_87_bias, AI_STATIC,
  190, 0x0,
  AI_SHAPE_INIT(4, 1, 105, 1, 1), AI_STRIDE_INIT(4, 4, 4, 420, 420),
  1, &conv2d_87_bias_array, NULL)

/* Tensor #191 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_87_output, AI_STATIC,
  191, 0x1,
  AI_SHAPE_INIT(4, 1, 105, 7, 7), AI_STRIDE_INIT(4, 1, 1, 105, 735),
  1, &conv2d_87_output_array, &conv2d_87_output_array_intq)

/* Tensor #192 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_87_scratch0, AI_STATIC,
  192, 0x0,
  AI_SHAPE_INIT(4, 1, 3570, 1, 1), AI_STRIDE_INIT(4, 1, 1, 3570, 3570),
  1, &conv2d_87_scratch0_array, NULL)

/* Tensor #193 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_87_weights, AI_STATIC,
  193, 0x1,
  AI_SHAPE_INIT(4, 630, 1, 1, 105), AI_STRIDE_INIT(4, 1, 630, 66150, 66150),
  1, &conv2d_87_weights_array, &conv2d_87_weights_array_intq)

/* Tensor #194 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_89_bias, AI_STATIC,
  194, 0x0,
  AI_SHAPE_INIT(4, 1, 630, 1, 1), AI_STRIDE_INIT(4, 4, 4, 2520, 2520),
  1, &conv2d_89_bias_array, NULL)

/* Tensor #195 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_89_output, AI_STATIC,
  195, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 7, 7), AI_STRIDE_INIT(4, 1, 1, 630, 4410),
  1, &conv2d_89_output_array, &conv2d_89_output_array_intq)

/* Tensor #196 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_89_scratch0, AI_STATIC,
  196, 0x0,
  AI_SHAPE_INIT(4, 1, 6720, 1, 1), AI_STRIDE_INIT(4, 1, 1, 6720, 6720),
  1, &conv2d_89_scratch0_array, NULL)

/* Tensor #197 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_89_weights, AI_STATIC,
  197, 0x1,
  AI_SHAPE_INIT(4, 105, 1, 1, 630), AI_STRIDE_INIT(4, 1, 105, 66150, 66150),
  1, &conv2d_89_weights_array, &conv2d_89_weights_array_intq)

/* Tensor #198 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_8_bias, AI_STATIC,
  198, 0x0,
  AI_SHAPE_INIT(4, 1, 21, 1, 1), AI_STRIDE_INIT(4, 4, 4, 84, 84),
  1, &conv2d_8_bias_array, NULL)

/* Tensor #199 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_8_output, AI_STATIC,
  199, 0x1,
  AI_SHAPE_INIT(4, 1, 21, 112, 112), AI_STRIDE_INIT(4, 1, 1, 21, 2352),
  1, &conv2d_8_output_array, &conv2d_8_output_array_intq)

/* Tensor #200 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_8_pad_before_output, AI_STATIC,
  200, 0x1,
  AI_SHAPE_INIT(4, 1, 21, 114, 114), AI_STRIDE_INIT(4, 1, 1, 21, 2394),
  1, &conv2d_8_pad_before_output_array, &conv2d_8_pad_before_output_array_intq)

/* Tensor #201 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_8_scratch0, AI_STATIC,
  201, 0x0,
  AI_SHAPE_INIT(4, 1, 778, 1, 1), AI_STRIDE_INIT(4, 1, 1, 778, 778),
  1, &conv2d_8_scratch0_array, NULL)

/* Tensor #202 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_8_weights, AI_STATIC,
  202, 0x1,
  AI_SHAPE_INIT(4, 21, 3, 3, 1), AI_STRIDE_INIT(4, 1, 21, 21, 63),
  1, &conv2d_8_weights_array, &conv2d_8_weights_array_intq)

/* Tensor #203 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_92_bias, AI_STATIC,
  203, 0x0,
  AI_SHAPE_INIT(4, 1, 630, 1, 1), AI_STRIDE_INIT(4, 4, 4, 2520, 2520),
  1, &conv2d_92_bias_array, NULL)

/* Tensor #204 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_92_output, AI_STATIC,
  204, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 7, 7), AI_STRIDE_INIT(4, 1, 1, 630, 4410),
  1, &conv2d_92_output_array, &conv2d_92_output_array_intq)

/* Tensor #205 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_92_pad_before_output, AI_STATIC,
  205, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 9, 9), AI_STRIDE_INIT(4, 1, 1, 630, 5670),
  1, &conv2d_92_pad_before_output_array, &conv2d_92_pad_before_output_array_intq)

/* Tensor #206 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_92_scratch0, AI_STATIC,
  206, 0x0,
  AI_SHAPE_INIT(4, 1, 23311, 1, 1), AI_STRIDE_INIT(4, 1, 1, 23311, 23311),
  1, &conv2d_92_scratch0_array, NULL)

/* Tensor #207 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_92_weights, AI_STATIC,
  207, 0x1,
  AI_SHAPE_INIT(4, 630, 3, 3, 1), AI_STRIDE_INIT(4, 1, 630, 630, 1890),
  1, &conv2d_92_weights_array, &conv2d_92_weights_array_intq)

/* Tensor #208 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_93_bias, AI_STATIC,
  208, 0x0,
  AI_SHAPE_INIT(4, 1, 105, 1, 1), AI_STRIDE_INIT(4, 4, 4, 420, 420),
  1, &conv2d_93_bias_array, NULL)

/* Tensor #209 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_93_output, AI_STATIC,
  209, 0x1,
  AI_SHAPE_INIT(4, 1, 105, 7, 7), AI_STRIDE_INIT(4, 1, 1, 105, 735),
  1, &conv2d_93_output_array, &conv2d_93_output_array_intq)

/* Tensor #210 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_93_scratch0, AI_STATIC,
  210, 0x0,
  AI_SHAPE_INIT(4, 1, 3570, 1, 1), AI_STRIDE_INIT(4, 1, 1, 3570, 3570),
  1, &conv2d_93_scratch0_array, NULL)

/* Tensor #211 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_93_weights, AI_STATIC,
  211, 0x1,
  AI_SHAPE_INIT(4, 630, 1, 1, 105), AI_STRIDE_INIT(4, 1, 630, 66150, 66150),
  1, &conv2d_93_weights_array, &conv2d_93_weights_array_intq)

/* Tensor #212 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_95_bias, AI_STATIC,
  212, 0x0,
  AI_SHAPE_INIT(4, 1, 630, 1, 1), AI_STRIDE_INIT(4, 4, 4, 2520, 2520),
  1, &conv2d_95_bias_array, NULL)

/* Tensor #213 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_95_output, AI_STATIC,
  213, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 7, 7), AI_STRIDE_INIT(4, 1, 1, 630, 4410),
  1, &conv2d_95_output_array, &conv2d_95_output_array_intq)

/* Tensor #214 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_95_scratch0, AI_STATIC,
  214, 0x0,
  AI_SHAPE_INIT(4, 1, 6720, 1, 1), AI_STRIDE_INIT(4, 1, 1, 6720, 6720),
  1, &conv2d_95_scratch0_array, NULL)

/* Tensor #215 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_95_weights, AI_STATIC,
  215, 0x1,
  AI_SHAPE_INIT(4, 105, 1, 1, 630), AI_STRIDE_INIT(4, 1, 105, 66150, 66150),
  1, &conv2d_95_weights_array, &conv2d_95_weights_array_intq)

/* Tensor #216 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_98_bias, AI_STATIC,
  216, 0x0,
  AI_SHAPE_INIT(4, 1, 630, 1, 1), AI_STRIDE_INIT(4, 4, 4, 2520, 2520),
  1, &conv2d_98_bias_array, NULL)

/* Tensor #217 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_98_output, AI_STATIC,
  217, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 7, 7), AI_STRIDE_INIT(4, 1, 1, 630, 4410),
  1, &conv2d_98_output_array, &conv2d_98_output_array_intq)

/* Tensor #218 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_98_pad_before_output, AI_STATIC,
  218, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 9, 9), AI_STRIDE_INIT(4, 1, 1, 630, 5670),
  1, &conv2d_98_pad_before_output_array, &conv2d_98_pad_before_output_array_intq)

/* Tensor #219 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_98_scratch0, AI_STATIC,
  219, 0x0,
  AI_SHAPE_INIT(4, 1, 23311, 1, 1), AI_STRIDE_INIT(4, 1, 1, 23311, 23311),
  1, &conv2d_98_scratch0_array, NULL)

/* Tensor #220 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_98_weights, AI_STATIC,
  220, 0x1,
  AI_SHAPE_INIT(4, 630, 3, 3, 1), AI_STRIDE_INIT(4, 1, 630, 630, 1890),
  1, &conv2d_98_weights_array, &conv2d_98_weights_array_intq)

/* Tensor #221 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_99_bias, AI_STATIC,
  221, 0x0,
  AI_SHAPE_INIT(4, 1, 211, 1, 1), AI_STRIDE_INIT(4, 4, 4, 844, 844),
  1, &conv2d_99_bias_array, NULL)

/* Tensor #222 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_99_output, AI_STATIC,
  222, 0x1,
  AI_SHAPE_INIT(4, 1, 211, 7, 7), AI_STRIDE_INIT(4, 1, 1, 211, 1477),
  1, &conv2d_99_output_array, &conv2d_99_output_array_intq)

/* Tensor #223 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_99_scratch0, AI_STATIC,
  223, 0x0,
  AI_SHAPE_INIT(4, 1, 4630, 1, 1), AI_STRIDE_INIT(4, 1, 1, 4630, 4630),
  1, &conv2d_99_scratch0_array, NULL)

/* Tensor #224 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_99_weights, AI_STATIC,
  224, 0x1,
  AI_SHAPE_INIT(4, 630, 1, 1, 211), AI_STRIDE_INIT(4, 1, 630, 132930, 132930),
  1, &conv2d_99_weights_array, &conv2d_99_weights_array_intq)

/* Tensor #225 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_9_bias, AI_STATIC,
  225, 0x0,
  AI_SHAPE_INIT(4, 1, 10, 1, 1), AI_STRIDE_INIT(4, 4, 4, 40, 40),
  1, &conv2d_9_bias_array, NULL)

/* Tensor #226 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_9_output, AI_STATIC,
  226, 0x1,
  AI_SHAPE_INIT(4, 1, 10, 112, 112), AI_STRIDE_INIT(4, 1, 1, 10, 1120),
  1, &conv2d_9_output_array, &conv2d_9_output_array_intq)

/* Tensor #227 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_9_scratch0, AI_STATIC,
  227, 0x0,
  AI_SHAPE_INIT(4, 1, 184, 1, 1), AI_STRIDE_INIT(4, 1, 1, 184, 184),
  1, &conv2d_9_scratch0_array, NULL)

/* Tensor #228 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_9_weights, AI_STATIC,
  228, 0x1,
  AI_SHAPE_INIT(4, 21, 1, 1, 10), AI_STRIDE_INIT(4, 1, 21, 210, 210),
  1, &conv2d_9_weights_array, &conv2d_9_weights_array_intq)

/* Tensor #229 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_11_output, AI_STATIC,
  229, 0x1,
  AI_SHAPE_INIT(4, 1, 60, 112, 112), AI_STRIDE_INIT(4, 1, 1, 60, 6720),
  1, &eltwise_11_output_array, &eltwise_11_output_array_intq)

/* Tensor #230 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_16_output, AI_STATIC,
  230, 0x1,
  AI_SHAPE_INIT(4, 1, 90, 56, 56), AI_STRIDE_INIT(4, 1, 1, 90, 5040),
  1, &eltwise_16_output_array, &eltwise_16_output_array_intq)

/* Tensor #231 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_20_output, AI_STATIC,
  231, 0x1,
  AI_SHAPE_INIT(4, 1, 15, 56, 56), AI_STRIDE_INIT(4, 1, 1, 15, 840),
  1, &eltwise_20_output_array, &eltwise_20_output_array_intq)

/* Tensor #232 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_22_output, AI_STATIC,
  232, 0x1,
  AI_SHAPE_INIT(4, 1, 90, 56, 56), AI_STRIDE_INIT(4, 1, 1, 90, 5040),
  1, &eltwise_22_output_array, &eltwise_22_output_array_intq)

/* Tensor #233 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_27_output, AI_STATIC,
  233, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 28, 28), AI_STRIDE_INIT(4, 1, 1, 126, 3528),
  1, &eltwise_27_output_array, &eltwise_27_output_array_intq)

/* Tensor #234 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_2_output, AI_STATIC,
  234, 0x1,
  AI_SHAPE_INIT(4, 1, 3, 224, 224), AI_STRIDE_INIT(4, 1, 1, 3, 672),
  1, &eltwise_2_output_array, &eltwise_2_output_array_intq)

/* Tensor #235 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_31_output, AI_STATIC,
  235, 0x1,
  AI_SHAPE_INIT(4, 1, 21, 28, 28), AI_STRIDE_INIT(4, 1, 1, 21, 588),
  1, &eltwise_31_output_array, &eltwise_31_output_array_intq)

/* Tensor #236 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_33_output, AI_STATIC,
  236, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 28, 28), AI_STRIDE_INIT(4, 1, 1, 126, 3528),
  1, &eltwise_33_output_array, &eltwise_33_output_array_intq)

/* Tensor #237 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_37_output, AI_STATIC,
  237, 0x1,
  AI_SHAPE_INIT(4, 1, 21, 28, 28), AI_STRIDE_INIT(4, 1, 1, 21, 588),
  1, &eltwise_37_output_array, &eltwise_37_output_array_intq)

/* Tensor #238 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_39_output, AI_STATIC,
  238, 0x1,
  AI_SHAPE_INIT(4, 1, 126, 28, 28), AI_STRIDE_INIT(4, 1, 1, 126, 3528),
  1, &eltwise_39_output_array, &eltwise_39_output_array_intq)

/* Tensor #239 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_44_output, AI_STATIC,
  239, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &eltwise_44_output_array, &eltwise_44_output_array_intq)

/* Tensor #240 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_48_output, AI_STATIC,
  240, 0x1,
  AI_SHAPE_INIT(4, 1, 42, 14, 14), AI_STRIDE_INIT(4, 1, 1, 42, 588),
  1, &eltwise_48_output_array, &eltwise_48_output_array_intq)

/* Tensor #241 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_50_output, AI_STATIC,
  241, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &eltwise_50_output_array, &eltwise_50_output_array_intq)

/* Tensor #242 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_54_output, AI_STATIC,
  242, 0x1,
  AI_SHAPE_INIT(4, 1, 42, 14, 14), AI_STRIDE_INIT(4, 1, 1, 42, 588),
  1, &eltwise_54_output_array, &eltwise_54_output_array_intq)

/* Tensor #243 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_56_output, AI_STATIC,
  243, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &eltwise_56_output_array, &eltwise_56_output_array_intq)

/* Tensor #244 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_60_output, AI_STATIC,
  244, 0x1,
  AI_SHAPE_INIT(4, 1, 42, 14, 14), AI_STRIDE_INIT(4, 1, 1, 42, 588),
  1, &eltwise_60_output_array, &eltwise_60_output_array_intq)

/* Tensor #245 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_62_output, AI_STATIC,
  245, 0x1,
  AI_SHAPE_INIT(4, 1, 252, 14, 14), AI_STRIDE_INIT(4, 1, 1, 252, 3528),
  1, &eltwise_62_output_array, &eltwise_62_output_array_intq)

/* Tensor #246 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_67_output, AI_STATIC,
  246, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 14, 14), AI_STRIDE_INIT(4, 1, 1, 378, 5292),
  1, &eltwise_67_output_array, &eltwise_67_output_array_intq)

/* Tensor #247 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_6_output, AI_STATIC,
  247, 0x1,
  AI_SHAPE_INIT(4, 1, 21, 112, 112), AI_STRIDE_INIT(4, 1, 1, 21, 2352),
  1, &eltwise_6_output_array, &eltwise_6_output_array_intq)

/* Tensor #248 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_71_output, AI_STATIC,
  248, 0x1,
  AI_SHAPE_INIT(4, 1, 63, 14, 14), AI_STRIDE_INIT(4, 1, 1, 63, 882),
  1, &eltwise_71_output_array, &eltwise_71_output_array_intq)

/* Tensor #249 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_73_output, AI_STATIC,
  249, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 14, 14), AI_STRIDE_INIT(4, 1, 1, 378, 5292),
  1, &eltwise_73_output_array, &eltwise_73_output_array_intq)

/* Tensor #250 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_77_output, AI_STATIC,
  250, 0x1,
  AI_SHAPE_INIT(4, 1, 63, 14, 14), AI_STRIDE_INIT(4, 1, 1, 63, 882),
  1, &eltwise_77_output_array, &eltwise_77_output_array_intq)

/* Tensor #251 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_79_output, AI_STATIC,
  251, 0x1,
  AI_SHAPE_INIT(4, 1, 378, 14, 14), AI_STRIDE_INIT(4, 1, 1, 378, 5292),
  1, &eltwise_79_output_array, &eltwise_79_output_array_intq)

/* Tensor #252 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_84_output, AI_STATIC,
  252, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 7, 7), AI_STRIDE_INIT(4, 1, 1, 630, 4410),
  1, &eltwise_84_output_array, &eltwise_84_output_array_intq)

/* Tensor #253 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_88_output, AI_STATIC,
  253, 0x1,
  AI_SHAPE_INIT(4, 1, 105, 7, 7), AI_STRIDE_INIT(4, 1, 1, 105, 735),
  1, &eltwise_88_output_array, &eltwise_88_output_array_intq)

/* Tensor #254 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_90_output, AI_STATIC,
  254, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 7, 7), AI_STRIDE_INIT(4, 1, 1, 630, 4410),
  1, &eltwise_90_output_array, &eltwise_90_output_array_intq)

/* Tensor #255 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_94_output, AI_STATIC,
  255, 0x1,
  AI_SHAPE_INIT(4, 1, 105, 7, 7), AI_STRIDE_INIT(4, 1, 1, 105, 735),
  1, &eltwise_94_output_array, &eltwise_94_output_array_intq)

/* Tensor #256 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_96_output, AI_STATIC,
  256, 0x1,
  AI_SHAPE_INIT(4, 1, 630, 7, 7), AI_STRIDE_INIT(4, 1, 1, 630, 4410),
  1, &eltwise_96_output_array, &eltwise_96_output_array_intq)

/* Tensor #257 */
AI_TENSOR_OBJ_DECLARE(
  gemm_101_bias, AI_STATIC,
  257, 0x0,
  AI_SHAPE_INIT(4, 1, 100, 1, 1), AI_STRIDE_INIT(4, 4, 4, 400, 400),
  1, &gemm_101_bias_array, NULL)

/* Tensor #258 */
AI_TENSOR_OBJ_DECLARE(
  gemm_101_output, AI_STATIC,
  258, 0x1,
  AI_SHAPE_INIT(4, 1, 100, 1, 1), AI_STRIDE_INIT(4, 1, 1, 100, 100),
  1, &gemm_101_output_array, &gemm_101_output_array_intq)

/* Tensor #259 */
AI_TENSOR_OBJ_DECLARE(
  gemm_101_scratch0, AI_STATIC,
  259, 0x0,
  AI_SHAPE_INIT(4, 1, 211, 1, 1), AI_STRIDE_INIT(4, 2, 2, 422, 422),
  1, &gemm_101_scratch0_array, NULL)

/* Tensor #260 */
AI_TENSOR_OBJ_DECLARE(
  gemm_101_weights, AI_STATIC,
  260, 0x1,
  AI_SHAPE_INIT(4, 211, 100, 1, 1), AI_STRIDE_INIT(4, 1, 211, 21100, 21100),
  1, &gemm_101_weights_array, &gemm_101_weights_array_intq)

/* Tensor #261 */
AI_TENSOR_OBJ_DECLARE(
  onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D, AI_STATIC,
  261, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D_array, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D_array_intq)

/* Tensor #262 */
AI_TENSOR_OBJ_DECLARE(
  onnx_tf_prefix__model_conv1_Divonnx_tf_prefix__model_conv1_Constant_4D, AI_STATIC,
  262, 0x1,
  AI_SHAPE_INIT(4, 1, 1, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1, 1),
  1, &onnx_tf_prefix__model_conv1_Divonnx_tf_prefix__model_conv1_Constant_4D_array, &onnx_tf_prefix__model_conv1_Divonnx_tf_prefix__model_conv1_Constant_4D_array_intq)

/* Tensor #263 */
AI_TENSOR_OBJ_DECLARE(
  pool_100_output, AI_STATIC,
  263, 0x1,
  AI_SHAPE_INIT(4, 1, 211, 1, 1), AI_STRIDE_INIT(4, 1, 1, 211, 211),
  1, &pool_100_output_array, &pool_100_output_array_intq)

/* Tensor #264 */
AI_TENSOR_OBJ_DECLARE(
  serving_default_input0_output, AI_STATIC,
  264, 0x1,
  AI_SHAPE_INIT(4, 1, 3, 224, 224), AI_STRIDE_INIT(4, 1, 1, 3, 672),
  1, &serving_default_input0_output_array, &serving_default_input0_output_array_intq)



/**  Layer declarations section  **********************************************/


AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_101_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &pool_100_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_101_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_101_weights, &gemm_101_bias),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_101_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_101_layer, 101,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense_integer_SSSA,
  &gemm_101_chain,
  NULL, &gemm_101_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  pool_100_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_99_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &pool_100_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  pool_100_layer, 100,
  POOL_TYPE, 0x0, NULL,
  pool, forward_ap_integer_INT8,
  &pool_100_chain,
  NULL, &gemm_101_layer, AI_STATIC, 
  .pool_size = AI_SHAPE_2D_INIT(7, 7), 
  .pool_stride = AI_SHAPE_2D_INIT(1, 1), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_99_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_98_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_99_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_99_weights, &conv2d_99_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_99_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_99_layer, 99,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_99_chain,
  NULL, &pool_100_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_98_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_98_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_98_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_98_weights, &conv2d_98_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_98_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_98_layer, 98,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_98_chain,
  NULL, &conv2d_99_layer, AI_STATIC, 
  .groups = 630, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_98_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_98_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_98_pad_before_value_data, conv2d_98_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_98_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_96_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_98_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_98_pad_before_layer, 97,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_98_pad_before_chain,
  NULL, &conv2d_98_layer, AI_STATIC, 
  .value = &conv2d_98_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_96_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_95_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_96_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_96_layer, 96,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_96_chain,
  NULL, &conv2d_98_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_95_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_94_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_95_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_95_weights, &conv2d_95_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_95_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_95_layer, 95,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_95_chain,
  NULL, &eltwise_96_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_94_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_88_output, &conv2d_93_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_94_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_94_layer, 94,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_94_chain,
  NULL, &conv2d_95_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_93_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_92_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_93_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_93_weights, &conv2d_93_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_93_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_93_layer, 93,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_93_chain,
  NULL, &eltwise_94_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_92_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_92_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_92_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_92_weights, &conv2d_92_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_92_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_92_layer, 92,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_92_chain,
  NULL, &conv2d_93_layer, AI_STATIC, 
  .groups = 630, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_92_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_92_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_92_pad_before_value_data, conv2d_92_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_92_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_90_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_92_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_92_pad_before_layer, 91,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_92_pad_before_chain,
  NULL, &conv2d_92_layer, AI_STATIC, 
  .value = &conv2d_92_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_90_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_89_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_90_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_90_layer, 90,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_90_chain,
  NULL, &conv2d_92_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_89_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_88_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_89_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_89_weights, &conv2d_89_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_89_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_89_layer, 89,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_89_chain,
  NULL, &eltwise_90_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_88_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_82_output, &conv2d_87_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_88_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_88_layer, 88,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_88_chain,
  NULL, &conv2d_89_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_87_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_86_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_87_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_87_weights, &conv2d_87_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_87_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_87_layer, 87,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_87_chain,
  NULL, &eltwise_88_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_86_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_86_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_86_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_86_weights, &conv2d_86_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_86_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_86_layer, 86,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_86_chain,
  NULL, &conv2d_87_layer, AI_STATIC, 
  .groups = 630, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_86_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_86_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_86_pad_before_value_data, conv2d_86_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_86_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_84_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_86_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_86_pad_before_layer, 85,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_86_pad_before_chain,
  NULL, &conv2d_86_layer, AI_STATIC, 
  .value = &conv2d_86_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_84_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_83_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_84_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_84_layer, 84,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_84_chain,
  NULL, &conv2d_86_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_83_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_82_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_83_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_83_weights, &conv2d_83_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_83_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_83_layer, 83,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_83_chain,
  NULL, &eltwise_84_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_82_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_81_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_82_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_82_weights, &conv2d_82_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_82_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_82_layer, 82,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_82_chain,
  NULL, &conv2d_83_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_81_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_81_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_81_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_81_weights, &conv2d_81_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_81_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_81_layer, 81,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_81_chain,
  NULL, &conv2d_82_layer, AI_STATIC, 
  .groups = 378, 
  .filter_stride = AI_SHAPE_2D_INIT(2, 2), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_81_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_81_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_81_pad_before_value_data, conv2d_81_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_81_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_79_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_81_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_81_pad_before_layer, 80,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_81_pad_before_chain,
  NULL, &conv2d_81_layer, AI_STATIC, 
  .value = &conv2d_81_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_79_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_78_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_79_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_79_layer, 79,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_79_chain,
  NULL, &conv2d_81_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_78_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_77_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_78_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_78_weights, &conv2d_78_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_78_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_78_layer, 78,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_78_chain,
  NULL, &eltwise_79_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_77_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_71_output, &conv2d_76_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_77_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_77_layer, 77,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_77_chain,
  NULL, &conv2d_78_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_76_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_75_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_76_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_76_weights, &conv2d_76_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_76_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_76_layer, 76,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_76_chain,
  NULL, &eltwise_77_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_75_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_75_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_75_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_75_weights, &conv2d_75_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_75_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_75_layer, 75,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_75_chain,
  NULL, &conv2d_76_layer, AI_STATIC, 
  .groups = 378, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_75_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_75_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_75_pad_before_value_data, conv2d_75_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_75_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_73_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_75_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_75_pad_before_layer, 74,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_75_pad_before_chain,
  NULL, &conv2d_75_layer, AI_STATIC, 
  .value = &conv2d_75_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_73_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_72_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_73_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_73_layer, 73,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_73_chain,
  NULL, &conv2d_75_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_72_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_71_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_72_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_72_weights, &conv2d_72_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_72_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_72_layer, 72,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_72_chain,
  NULL, &eltwise_73_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_71_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_65_output, &conv2d_70_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_71_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_71_layer, 71,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_71_chain,
  NULL, &conv2d_72_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_70_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_69_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_70_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_70_weights, &conv2d_70_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_70_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_70_layer, 70,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_70_chain,
  NULL, &eltwise_71_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_69_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_69_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_69_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_69_weights, &conv2d_69_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_69_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_69_layer, 69,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_69_chain,
  NULL, &conv2d_70_layer, AI_STATIC, 
  .groups = 378, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_69_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_69_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_69_pad_before_value_data, conv2d_69_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_69_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_67_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_69_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_69_pad_before_layer, 68,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_69_pad_before_chain,
  NULL, &conv2d_69_layer, AI_STATIC, 
  .value = &conv2d_69_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_67_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_66_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_67_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_67_layer, 67,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_67_chain,
  NULL, &conv2d_69_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_66_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_65_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_66_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_66_weights, &conv2d_66_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_66_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_66_layer, 66,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_66_chain,
  NULL, &eltwise_67_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_65_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_64_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_65_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_65_weights, &conv2d_65_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_65_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_65_layer, 65,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_65_chain,
  NULL, &conv2d_66_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_64_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_64_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_64_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_64_weights, &conv2d_64_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_64_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_64_layer, 64,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_64_chain,
  NULL, &conv2d_65_layer, AI_STATIC, 
  .groups = 252, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_64_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_64_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_64_pad_before_value_data, conv2d_64_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_64_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_62_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_64_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_64_pad_before_layer, 63,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_64_pad_before_chain,
  NULL, &conv2d_64_layer, AI_STATIC, 
  .value = &conv2d_64_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_62_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_61_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_62_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_62_layer, 62,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_62_chain,
  NULL, &conv2d_64_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_61_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_60_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_61_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_61_weights, &conv2d_61_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_61_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_61_layer, 61,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_61_chain,
  NULL, &eltwise_62_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_60_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_54_output, &conv2d_59_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_60_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_60_layer, 60,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_60_chain,
  NULL, &conv2d_61_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_59_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_58_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_59_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_59_weights, &conv2d_59_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_59_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_59_layer, 59,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_59_chain,
  NULL, &eltwise_60_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_58_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_58_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_58_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_58_weights, &conv2d_58_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_58_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_58_layer, 58,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_58_chain,
  NULL, &conv2d_59_layer, AI_STATIC, 
  .groups = 252, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_58_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_58_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_58_pad_before_value_data, conv2d_58_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_58_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_56_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_58_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_58_pad_before_layer, 57,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_58_pad_before_chain,
  NULL, &conv2d_58_layer, AI_STATIC, 
  .value = &conv2d_58_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_56_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_55_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_56_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_56_layer, 56,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_56_chain,
  NULL, &conv2d_58_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_55_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_54_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_55_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_55_weights, &conv2d_55_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_55_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_55_layer, 55,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_55_chain,
  NULL, &eltwise_56_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_54_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_48_output, &conv2d_53_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_54_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_54_layer, 54,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_54_chain,
  NULL, &conv2d_55_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_53_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_52_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_53_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_53_weights, &conv2d_53_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_53_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_53_layer, 53,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_53_chain,
  NULL, &eltwise_54_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_52_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_52_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_52_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_52_weights, &conv2d_52_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_52_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_52_layer, 52,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_52_chain,
  NULL, &conv2d_53_layer, AI_STATIC, 
  .groups = 252, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_52_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_52_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_52_pad_before_value_data, conv2d_52_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_52_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_50_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_52_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_52_pad_before_layer, 51,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_52_pad_before_chain,
  NULL, &conv2d_52_layer, AI_STATIC, 
  .value = &conv2d_52_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_50_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_49_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_50_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_50_layer, 50,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_50_chain,
  NULL, &conv2d_52_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_49_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_48_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_49_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_49_weights, &conv2d_49_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_49_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_49_layer, 49,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_49_chain,
  NULL, &eltwise_50_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_48_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_42_output, &conv2d_47_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_48_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_48_layer, 48,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_48_chain,
  NULL, &conv2d_49_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_47_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_46_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_47_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_47_weights, &conv2d_47_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_47_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_47_layer, 47,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_47_chain,
  NULL, &eltwise_48_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_46_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_46_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_46_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_46_weights, &conv2d_46_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_46_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_46_layer, 46,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_46_chain,
  NULL, &conv2d_47_layer, AI_STATIC, 
  .groups = 252, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_46_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_46_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_46_pad_before_value_data, conv2d_46_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_46_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_44_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_46_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_46_pad_before_layer, 45,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_46_pad_before_chain,
  NULL, &conv2d_46_layer, AI_STATIC, 
  .value = &conv2d_46_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_44_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_43_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_44_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_44_layer, 44,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_44_chain,
  NULL, &conv2d_46_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_43_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_42_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_43_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_43_weights, &conv2d_43_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_43_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_43_layer, 43,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_43_chain,
  NULL, &eltwise_44_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_42_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_41_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_42_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_42_weights, &conv2d_42_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_42_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_42_layer, 42,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_42_chain,
  NULL, &conv2d_43_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_41_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_41_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_41_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_41_weights, &conv2d_41_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_41_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_41_layer, 41,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_41_chain,
  NULL, &conv2d_42_layer, AI_STATIC, 
  .groups = 126, 
  .filter_stride = AI_SHAPE_2D_INIT(2, 2), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_41_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_41_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_41_pad_before_value_data, conv2d_41_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_41_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_39_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_41_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_41_pad_before_layer, 40,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_41_pad_before_chain,
  NULL, &conv2d_41_layer, AI_STATIC, 
  .value = &conv2d_41_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_39_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_38_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_39_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_39_layer, 39,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_39_chain,
  NULL, &conv2d_41_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_38_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_37_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_38_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_38_weights, &conv2d_38_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_38_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_38_layer, 38,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_38_chain,
  NULL, &eltwise_39_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_37_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_31_output, &conv2d_36_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_37_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_37_layer, 37,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_37_chain,
  NULL, &conv2d_38_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_36_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_35_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_36_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_36_weights, &conv2d_36_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_36_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_36_layer, 36,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_36_chain,
  NULL, &eltwise_37_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_35_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_35_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_35_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_35_weights, &conv2d_35_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_35_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_35_layer, 35,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_35_chain,
  NULL, &conv2d_36_layer, AI_STATIC, 
  .groups = 126, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_35_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_35_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_35_pad_before_value_data, conv2d_35_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_35_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_33_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_35_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_35_pad_before_layer, 34,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_35_pad_before_chain,
  NULL, &conv2d_35_layer, AI_STATIC, 
  .value = &conv2d_35_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_33_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_32_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_33_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_33_layer, 33,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_33_chain,
  NULL, &conv2d_35_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_32_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_31_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_32_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_32_weights, &conv2d_32_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_32_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_32_layer, 32,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_32_chain,
  NULL, &eltwise_33_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_31_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_25_output, &conv2d_30_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_31_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_31_layer, 31,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_31_chain,
  NULL, &conv2d_32_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_30_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_29_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_30_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_30_weights, &conv2d_30_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_30_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_30_layer, 30,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_30_chain,
  NULL, &eltwise_31_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_29_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_29_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_29_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_29_weights, &conv2d_29_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_29_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_29_layer, 29,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_29_chain,
  NULL, &conv2d_30_layer, AI_STATIC, 
  .groups = 126, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_29_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_29_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_29_pad_before_value_data, conv2d_29_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_29_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_27_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_29_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_29_pad_before_layer, 28,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_29_pad_before_chain,
  NULL, &conv2d_29_layer, AI_STATIC, 
  .value = &conv2d_29_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_27_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_26_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_27_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_27_layer, 27,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_27_chain,
  NULL, &conv2d_29_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_26_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_25_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_26_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_26_weights, &conv2d_26_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_26_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_26_layer, 26,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_26_chain,
  NULL, &eltwise_27_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_25_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_24_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_25_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_25_weights, &conv2d_25_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_25_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_25_layer, 25,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_25_chain,
  NULL, &conv2d_26_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_24_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_24_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_24_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_24_weights, &conv2d_24_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_24_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_24_layer, 24,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_24_chain,
  NULL, &conv2d_25_layer, AI_STATIC, 
  .groups = 90, 
  .filter_stride = AI_SHAPE_2D_INIT(2, 2), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_24_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_24_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_24_pad_before_value_data, conv2d_24_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_24_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_22_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_24_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_24_pad_before_layer, 23,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_24_pad_before_chain,
  NULL, &conv2d_24_layer, AI_STATIC, 
  .value = &conv2d_24_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_22_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_21_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_22_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_22_layer, 22,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_22_chain,
  NULL, &conv2d_24_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_21_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_20_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_21_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_21_weights, &conv2d_21_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_21_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_21_layer, 21,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_21_chain,
  NULL, &eltwise_22_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_20_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_14_output, &conv2d_19_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_20_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_20_layer, 20,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_20_chain,
  NULL, &conv2d_21_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_19_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_18_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_19_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_19_weights, &conv2d_19_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_19_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_19_layer, 19,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_19_chain,
  NULL, &eltwise_20_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_18_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_18_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_18_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_18_weights, &conv2d_18_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_18_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_18_layer, 18,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_18_chain,
  NULL, &conv2d_19_layer, AI_STATIC, 
  .groups = 90, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_18_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_18_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_18_pad_before_value_data, conv2d_18_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_18_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_16_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_18_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_18_pad_before_layer, 17,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_18_pad_before_chain,
  NULL, &conv2d_18_layer, AI_STATIC, 
  .value = &conv2d_18_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_16_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_15_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_16_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_16_layer, 16,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_16_chain,
  NULL, &conv2d_18_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_15_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_14_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_15_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_15_weights, &conv2d_15_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_15_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_15_layer, 15,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_15_chain,
  NULL, &eltwise_16_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_14_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_13_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_14_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_14_weights, &conv2d_14_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_14_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_14_layer, 14,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_14_chain,
  NULL, &conv2d_15_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_13_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_13_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_13_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_13_weights, &conv2d_13_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_13_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_13_layer, 13,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_13_chain,
  NULL, &conv2d_14_layer, AI_STATIC, 
  .groups = 60, 
  .filter_stride = AI_SHAPE_2D_INIT(2, 2), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_13_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_13_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_13_pad_before_value_data, conv2d_13_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_13_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_11_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_13_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_13_pad_before_layer, 12,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_13_pad_before_chain,
  NULL, &conv2d_13_layer, AI_STATIC, 
  .value = &conv2d_13_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_11_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_10_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_11_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_11_layer, 11,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_11_chain,
  NULL, &conv2d_13_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_10_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_9_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_10_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_10_weights, &conv2d_10_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_10_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_10_layer, 10,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_10_chain,
  NULL, &eltwise_11_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_9_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_8_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_9_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_9_weights, &conv2d_9_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_9_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_9_layer, 9,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_9_chain,
  NULL, &conv2d_10_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_8_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_8_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_8_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_8_weights, &conv2d_8_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_8_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_8_layer, 8,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_3x3_sssa8_ch,
  &conv2d_8_chain,
  NULL, &conv2d_9_layer, AI_STATIC, 
  .groups = 21, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_8_pad_before_value_data[] = { -128 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_8_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_8_pad_before_value_data, conv2d_8_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_8_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_6_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_8_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_8_pad_before_layer, 7,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_8_pad_before_chain,
  NULL, &conv2d_8_layer, AI_STATIC, 
  .value = &conv2d_8_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_6_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_5_output, &onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_6_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_6_layer, 6,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_6_chain,
  NULL, &conv2d_8_pad_before_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_5_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_4_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_5_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_5_weights, &conv2d_5_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_5_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_5_layer, 5,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_5_chain,
  NULL, &eltwise_6_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_4_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_2_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_4_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_4_weights, &conv2d_4_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_4_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_4_layer, 3,
  OPTIMIZED_CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_conv2d_rgb_sssa8_ch,
  &conv2d_4_chain,
  NULL, &conv2d_5_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(2, 2), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 1, 1, 1, 1), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_2_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_1_output, &onnx_tf_prefix__model_conv1_Divonnx_tf_prefix__model_conv1_Constant_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_2_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_2_layer, 2,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_2_chain,
  NULL, &conv2d_4_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_1_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &serving_default_input0_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_1_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_1_weights, &conv2d_1_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_1_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_1_layer, 0,
  OPTIMIZED_CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_conv2d_rgb_sssa8_ch,
  &conv2d_1_chain,
  NULL, &eltwise_2_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 3, 3, 3, 3), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


#if (AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 845056, 1, 1),
    845056, NULL, NULL),
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 970144, 1, 1),
    970144, NULL, NULL),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_IN_NUM, &serving_default_input0_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_OUT_NUM, &gemm_101_output),
  &conv2d_1_layer, 0x1c4901a8, NULL)

#else

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 845056, 1, 1),
      845056, NULL, NULL)
  ),
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 970144, 1, 1),
      970144, NULL, NULL)
  ),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_IN_NUM, &serving_default_input0_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_NETWORK_OUT_NUM, &gemm_101_output),
  &conv2d_1_layer, 0x1c4901a8, NULL)

#endif	/*(AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)*/



/******************************************************************************/
AI_DECLARE_STATIC
ai_bool network_configure_activations(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_activations_map(g_network_activations_map, 1, params)) {
    /* Updating activations (byte) offsets */
    
    serving_default_input0_output_array.data = AI_PTR(g_network_activations_map[0] + 642352);
    serving_default_input0_output_array.data_start = AI_PTR(g_network_activations_map[0] + 642352);
    conv2d_1_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 792884);
    conv2d_1_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 792884);
    conv2d_1_output_array.data = AI_PTR(g_network_activations_map[0] + 491824);
    conv2d_1_output_array.data_start = AI_PTR(g_network_activations_map[0] + 491824);
    eltwise_2_output_array.data = AI_PTR(g_network_activations_map[0] + 643864);
    eltwise_2_output_array.data_start = AI_PTR(g_network_activations_map[0] + 643864);
    conv2d_4_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 794396);
    conv2d_4_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 794396);
    conv2d_4_output_array.data = AI_PTR(g_network_activations_map[0] + 380440);
    conv2d_4_output_array.data_start = AI_PTR(g_network_activations_map[0] + 380440);
    conv2d_5_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 380144);
    conv2d_5_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 380144);
    conv2d_5_output_array.data = AI_PTR(g_network_activations_map[0] + 643864);
    conv2d_5_output_array.data_start = AI_PTR(g_network_activations_map[0] + 643864);
    eltwise_6_output_array.data = AI_PTR(g_network_activations_map[0] + 643864);
    eltwise_6_output_array.data_start = AI_PTR(g_network_activations_map[0] + 643864);
    conv2d_8_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 634372);
    conv2d_8_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 634372);
    conv2d_8_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 907288);
    conv2d_8_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 907288);
    conv2d_8_output_array.data = AI_PTR(g_network_activations_map[0] + 370948);
    conv2d_8_output_array.data_start = AI_PTR(g_network_activations_map[0] + 370948);
    conv2d_9_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 370764);
    conv2d_9_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 370764);
    conv2d_9_output_array.data = AI_PTR(g_network_activations_map[0] + 782624);
    conv2d_9_output_array.data_start = AI_PTR(g_network_activations_map[0] + 782624);
    conv2d_10_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 781984);
    conv2d_10_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 781984);
    conv2d_10_output_array.data = AI_PTR(g_network_activations_map[0] + 29344);
    conv2d_10_output_array.data_start = AI_PTR(g_network_activations_map[0] + 29344);
    eltwise_11_output_array.data = AI_PTR(g_network_activations_map[0] + 29344);
    eltwise_11_output_array.data_start = AI_PTR(g_network_activations_map[0] + 29344);
    conv2d_13_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 2224);
    conv2d_13_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 2224);
    conv2d_13_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_13_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_13_output_array.data = AI_PTR(g_network_activations_map[0] + 781984);
    conv2d_13_output_array.data_start = AI_PTR(g_network_activations_map[0] + 781984);
    conv2d_14_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_14_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_14_output_array.data = AI_PTR(g_network_activations_map[0] + 392);
    conv2d_14_output_array.data_start = AI_PTR(g_network_activations_map[0] + 392);
    conv2d_15_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 47432);
    conv2d_15_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 47432);
    conv2d_15_output_array.data = AI_PTR(g_network_activations_map[0] + 48392);
    conv2d_15_output_array.data_start = AI_PTR(g_network_activations_map[0] + 48392);
    eltwise_16_output_array.data = AI_PTR(g_network_activations_map[0] + 330632);
    eltwise_16_output_array.data_start = AI_PTR(g_network_activations_map[0] + 330632);
    conv2d_18_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 612872);
    conv2d_18_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 612872);
    conv2d_18_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 47432);
    conv2d_18_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 47432);
    conv2d_18_output_array.data = AI_PTR(g_network_activations_map[0] + 50764);
    conv2d_18_output_array.data_start = AI_PTR(g_network_activations_map[0] + 50764);
    conv2d_19_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 47432);
    conv2d_19_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 47432);
    conv2d_19_output_array.data = AI_PTR(g_network_activations_map[0] + 333004);
    conv2d_19_output_array.data_start = AI_PTR(g_network_activations_map[0] + 333004);
    eltwise_20_output_array.data = AI_PTR(g_network_activations_map[0] + 47432);
    eltwise_20_output_array.data_start = AI_PTR(g_network_activations_map[0] + 47432);
    conv2d_21_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_21_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_21_output_array.data = AI_PTR(g_network_activations_map[0] + 94472);
    conv2d_21_output_array.data_start = AI_PTR(g_network_activations_map[0] + 94472);
    eltwise_22_output_array.data = AI_PTR(g_network_activations_map[0] + 376712);
    eltwise_22_output_array.data_start = AI_PTR(g_network_activations_map[0] + 376712);
    conv2d_24_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_24_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_24_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 302760);
    conv2d_24_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 302760);
    conv2d_24_output_array.data = AI_PTR(g_network_activations_map[0] + 306092);
    conv2d_24_output_array.data_start = AI_PTR(g_network_activations_map[0] + 306092);
    conv2d_25_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_25_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_25_output_array.data = AI_PTR(g_network_activations_map[0] + 572);
    conv2d_25_output_array.data_start = AI_PTR(g_network_activations_map[0] + 572);
    conv2d_26_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 17036);
    conv2d_26_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 17036);
    conv2d_26_output_array.data = AI_PTR(g_network_activations_map[0] + 18380);
    conv2d_26_output_array.data_start = AI_PTR(g_network_activations_map[0] + 18380);
    eltwise_27_output_array.data = AI_PTR(g_network_activations_map[0] + 117164);
    eltwise_27_output_array.data_start = AI_PTR(g_network_activations_map[0] + 117164);
    conv2d_29_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 215948);
    conv2d_29_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 215948);
    conv2d_29_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 17036);
    conv2d_29_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 17036);
    conv2d_29_output_array.data = AI_PTR(g_network_activations_map[0] + 21700);
    conv2d_29_output_array.data_start = AI_PTR(g_network_activations_map[0] + 21700);
    conv2d_30_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 17036);
    conv2d_30_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 17036);
    conv2d_30_output_array.data = AI_PTR(g_network_activations_map[0] + 120484);
    conv2d_30_output_array.data_start = AI_PTR(g_network_activations_map[0] + 120484);
    eltwise_31_output_array.data = AI_PTR(g_network_activations_map[0] + 17036);
    eltwise_31_output_array.data_start = AI_PTR(g_network_activations_map[0] + 17036);
    conv2d_32_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_32_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_32_output_array.data = AI_PTR(g_network_activations_map[0] + 33500);
    conv2d_32_output_array.data_start = AI_PTR(g_network_activations_map[0] + 33500);
    eltwise_33_output_array.data = AI_PTR(g_network_activations_map[0] + 132284);
    eltwise_33_output_array.data_start = AI_PTR(g_network_activations_map[0] + 132284);
    conv2d_35_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 231068);
    conv2d_35_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 231068);
    conv2d_35_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_35_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_35_output_array.data = AI_PTR(g_network_activations_map[0] + 33500);
    conv2d_35_output_array.data_start = AI_PTR(g_network_activations_map[0] + 33500);
    conv2d_36_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_36_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_36_output_array.data = AI_PTR(g_network_activations_map[0] + 132284);
    conv2d_36_output_array.data_start = AI_PTR(g_network_activations_map[0] + 132284);
    eltwise_37_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_37_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_38_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 16464);
    conv2d_38_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 16464);
    conv2d_38_output_array.data = AI_PTR(g_network_activations_map[0] + 17808);
    conv2d_38_output_array.data_start = AI_PTR(g_network_activations_map[0] + 17808);
    eltwise_39_output_array.data = AI_PTR(g_network_activations_map[0] + 116592);
    eltwise_39_output_array.data_start = AI_PTR(g_network_activations_map[0] + 116592);
    conv2d_41_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_41_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_41_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 113400);
    conv2d_41_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 113400);
    conv2d_41_output_array.data = AI_PTR(g_network_activations_map[0] + 118064);
    conv2d_41_output_array.data_start = AI_PTR(g_network_activations_map[0] + 118064);
    conv2d_42_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_42_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_42_output_array.data = AI_PTR(g_network_activations_map[0] + 924);
    conv2d_42_output_array.data_start = AI_PTR(g_network_activations_map[0] + 924);
    conv2d_43_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 9156);
    conv2d_43_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 9156);
    conv2d_43_output_array.data = AI_PTR(g_network_activations_map[0] + 11844);
    conv2d_43_output_array.data_start = AI_PTR(g_network_activations_map[0] + 11844);
    eltwise_44_output_array.data = AI_PTR(g_network_activations_map[0] + 61236);
    eltwise_44_output_array.data_start = AI_PTR(g_network_activations_map[0] + 61236);
    conv2d_46_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 110628);
    conv2d_46_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 110628);
    conv2d_46_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 9156);
    conv2d_46_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 9156);
    conv2d_46_output_array.data = AI_PTR(g_network_activations_map[0] + 18484);
    conv2d_46_output_array.data_start = AI_PTR(g_network_activations_map[0] + 18484);
    conv2d_47_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 9156);
    conv2d_47_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 9156);
    conv2d_47_output_array.data = AI_PTR(g_network_activations_map[0] + 67876);
    conv2d_47_output_array.data_start = AI_PTR(g_network_activations_map[0] + 67876);
    eltwise_48_output_array.data = AI_PTR(g_network_activations_map[0] + 9156);
    eltwise_48_output_array.data_start = AI_PTR(g_network_activations_map[0] + 9156);
    conv2d_49_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_49_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_49_output_array.data = AI_PTR(g_network_activations_map[0] + 17388);
    conv2d_49_output_array.data_start = AI_PTR(g_network_activations_map[0] + 17388);
    eltwise_50_output_array.data = AI_PTR(g_network_activations_map[0] + 66780);
    eltwise_50_output_array.data_start = AI_PTR(g_network_activations_map[0] + 66780);
    conv2d_52_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 116172);
    conv2d_52_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 116172);
    conv2d_52_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 17388);
    conv2d_52_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 17388);
    conv2d_52_output_array.data = AI_PTR(g_network_activations_map[0] + 26716);
    conv2d_52_output_array.data_start = AI_PTR(g_network_activations_map[0] + 26716);
    conv2d_53_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_53_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_53_output_array.data = AI_PTR(g_network_activations_map[0] + 17388);
    conv2d_53_output_array.data_start = AI_PTR(g_network_activations_map[0] + 17388);
    eltwise_54_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_54_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_55_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 8232);
    conv2d_55_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 8232);
    conv2d_55_output_array.data = AI_PTR(g_network_activations_map[0] + 10920);
    conv2d_55_output_array.data_start = AI_PTR(g_network_activations_map[0] + 10920);
    eltwise_56_output_array.data = AI_PTR(g_network_activations_map[0] + 60312);
    eltwise_56_output_array.data_start = AI_PTR(g_network_activations_map[0] + 60312);
    conv2d_58_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 109704);
    conv2d_58_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 109704);
    conv2d_58_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 8232);
    conv2d_58_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 8232);
    conv2d_58_output_array.data = AI_PTR(g_network_activations_map[0] + 17560);
    conv2d_58_output_array.data_start = AI_PTR(g_network_activations_map[0] + 17560);
    conv2d_59_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 8232);
    conv2d_59_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 8232);
    conv2d_59_output_array.data = AI_PTR(g_network_activations_map[0] + 66952);
    conv2d_59_output_array.data_start = AI_PTR(g_network_activations_map[0] + 66952);
    eltwise_60_output_array.data = AI_PTR(g_network_activations_map[0] + 8232);
    eltwise_60_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8232);
    conv2d_61_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_61_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_61_output_array.data = AI_PTR(g_network_activations_map[0] + 16464);
    conv2d_61_output_array.data_start = AI_PTR(g_network_activations_map[0] + 16464);
    eltwise_62_output_array.data = AI_PTR(g_network_activations_map[0] + 65856);
    eltwise_62_output_array.data_start = AI_PTR(g_network_activations_map[0] + 65856);
    conv2d_64_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_64_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_64_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 64512);
    conv2d_64_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 64512);
    conv2d_64_output_array.data = AI_PTR(g_network_activations_map[0] + 73840);
    conv2d_64_output_array.data_start = AI_PTR(g_network_activations_map[0] + 73840);
    conv2d_65_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_65_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_65_output_array.data = AI_PTR(g_network_activations_map[0] + 1640);
    conv2d_65_output_array.data_start = AI_PTR(g_network_activations_map[0] + 1640);
    conv2d_66_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 13988);
    conv2d_66_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 13988);
    conv2d_66_output_array.data = AI_PTR(g_network_activations_map[0] + 18020);
    conv2d_66_output_array.data_start = AI_PTR(g_network_activations_map[0] + 18020);
    eltwise_67_output_array.data = AI_PTR(g_network_activations_map[0] + 92108);
    eltwise_67_output_array.data_start = AI_PTR(g_network_activations_map[0] + 92108);
    conv2d_69_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 166196);
    conv2d_69_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 166196);
    conv2d_69_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 13988);
    conv2d_69_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 13988);
    conv2d_69_output_array.data = AI_PTR(g_network_activations_map[0] + 27976);
    conv2d_69_output_array.data_start = AI_PTR(g_network_activations_map[0] + 27976);
    conv2d_70_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 13988);
    conv2d_70_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 13988);
    conv2d_70_output_array.data = AI_PTR(g_network_activations_map[0] + 102064);
    conv2d_70_output_array.data_start = AI_PTR(g_network_activations_map[0] + 102064);
    eltwise_71_output_array.data = AI_PTR(g_network_activations_map[0] + 13988);
    eltwise_71_output_array.data_start = AI_PTR(g_network_activations_map[0] + 13988);
    conv2d_72_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_72_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_72_output_array.data = AI_PTR(g_network_activations_map[0] + 26336);
    conv2d_72_output_array.data_start = AI_PTR(g_network_activations_map[0] + 26336);
    eltwise_73_output_array.data = AI_PTR(g_network_activations_map[0] + 100424);
    eltwise_73_output_array.data_start = AI_PTR(g_network_activations_map[0] + 100424);
    conv2d_75_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 174512);
    conv2d_75_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 174512);
    conv2d_75_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_75_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_75_output_array.data = AI_PTR(g_network_activations_map[0] + 26336);
    conv2d_75_output_array.data_start = AI_PTR(g_network_activations_map[0] + 26336);
    conv2d_76_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_76_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_76_output_array.data = AI_PTR(g_network_activations_map[0] + 100424);
    conv2d_76_output_array.data_start = AI_PTR(g_network_activations_map[0] + 100424);
    eltwise_77_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    eltwise_77_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_78_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 12348);
    conv2d_78_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 12348);
    conv2d_78_output_array.data = AI_PTR(g_network_activations_map[0] + 16380);
    conv2d_78_output_array.data_start = AI_PTR(g_network_activations_map[0] + 16380);
    eltwise_79_output_array.data = AI_PTR(g_network_activations_map[0] + 90468);
    eltwise_79_output_array.data_start = AI_PTR(g_network_activations_map[0] + 90468);
    conv2d_81_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 164556);
    conv2d_81_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 164556);
    conv2d_81_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_81_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_81_output_array.data = AI_PTR(g_network_activations_map[0] + 13988);
    conv2d_81_output_array.data_start = AI_PTR(g_network_activations_map[0] + 13988);
    conv2d_82_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_82_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_82_output_array.data = AI_PTR(g_network_activations_map[0] + 2564);
    conv2d_82_output_array.data_start = AI_PTR(g_network_activations_map[0] + 2564);
    conv2d_83_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 7712);
    conv2d_83_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 7712);
    conv2d_83_output_array.data = AI_PTR(g_network_activations_map[0] + 14432);
    conv2d_83_output_array.data_start = AI_PTR(g_network_activations_map[0] + 14432);
    eltwise_84_output_array.data = AI_PTR(g_network_activations_map[0] + 45304);
    eltwise_84_output_array.data_start = AI_PTR(g_network_activations_map[0] + 45304);
    conv2d_86_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 76176);
    conv2d_86_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 76176);
    conv2d_86_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 7712);
    conv2d_86_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 7712);
    conv2d_86_output_array.data = AI_PTR(g_network_activations_map[0] + 31024);
    conv2d_86_output_array.data_start = AI_PTR(g_network_activations_map[0] + 31024);
    conv2d_87_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 7712);
    conv2d_87_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 7712);
    conv2d_87_output_array.data = AI_PTR(g_network_activations_map[0] + 11284);
    conv2d_87_output_array.data_start = AI_PTR(g_network_activations_map[0] + 11284);
    eltwise_88_output_array.data = AI_PTR(g_network_activations_map[0] + 16432);
    eltwise_88_output_array.data_start = AI_PTR(g_network_activations_map[0] + 16432);
    conv2d_89_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_89_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_89_output_array.data = AI_PTR(g_network_activations_map[0] + 21580);
    conv2d_89_output_array.data_start = AI_PTR(g_network_activations_map[0] + 21580);
    eltwise_90_output_array.data = AI_PTR(g_network_activations_map[0] + 52452);
    eltwise_90_output_array.data_start = AI_PTR(g_network_activations_map[0] + 52452);
    conv2d_92_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 83324);
    conv2d_92_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 83324);
    conv2d_92_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 21580);
    conv2d_92_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 21580);
    conv2d_92_output_array.data = AI_PTR(g_network_activations_map[0] + 44892);
    conv2d_92_output_array.data_start = AI_PTR(g_network_activations_map[0] + 44892);
    conv2d_93_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_93_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_93_output_array.data = AI_PTR(g_network_activations_map[0] + 3572);
    conv2d_93_output_array.data_start = AI_PTR(g_network_activations_map[0] + 3572);
    eltwise_94_output_array.data = AI_PTR(g_network_activations_map[0] + 8720);
    eltwise_94_output_array.data_start = AI_PTR(g_network_activations_map[0] + 8720);
    conv2d_95_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_95_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_95_output_array.data = AI_PTR(g_network_activations_map[0] + 13868);
    conv2d_95_output_array.data_start = AI_PTR(g_network_activations_map[0] + 13868);
    eltwise_96_output_array.data = AI_PTR(g_network_activations_map[0] + 44740);
    eltwise_96_output_array.data_start = AI_PTR(g_network_activations_map[0] + 44740);
    conv2d_98_pad_before_output_array.data = AI_PTR(g_network_activations_map[0] + 75612);
    conv2d_98_pad_before_output_array.data_start = AI_PTR(g_network_activations_map[0] + 75612);
    conv2d_98_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_98_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_98_output_array.data = AI_PTR(g_network_activations_map[0] + 23312);
    conv2d_98_output_array.data_start = AI_PTR(g_network_activations_map[0] + 23312);
    conv2d_99_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_99_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    conv2d_99_output_array.data = AI_PTR(g_network_activations_map[0] + 4632);
    conv2d_99_output_array.data_start = AI_PTR(g_network_activations_map[0] + 4632);
    pool_100_output_array.data = AI_PTR(g_network_activations_map[0] + 0);
    pool_100_output_array.data_start = AI_PTR(g_network_activations_map[0] + 0);
    gemm_101_scratch0_array.data = AI_PTR(g_network_activations_map[0] + 212);
    gemm_101_scratch0_array.data_start = AI_PTR(g_network_activations_map[0] + 212);
    gemm_101_output_array.data = AI_PTR(g_network_activations_map[0] + 636);
    gemm_101_output_array.data_start = AI_PTR(g_network_activations_map[0] + 636);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_ACTIVATIONS);
  return false;
}




/******************************************************************************/
AI_DECLARE_STATIC
ai_bool network_configure_weights(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_weights_map(g_network_weights_map, 1, params)) {
    /* Updating weights (byte) offsets */
    
    onnx_tf_prefix__model_conv1_Divonnx_tf_prefix__model_conv1_Constant_4D_array.format |= AI_FMT_FLAG_CONST;
    onnx_tf_prefix__model_conv1_Divonnx_tf_prefix__model_conv1_Constant_4D_array.data = AI_PTR(g_network_weights_map[0] + 0);
    onnx_tf_prefix__model_conv1_Divonnx_tf_prefix__model_conv1_Constant_4D_array.data_start = AI_PTR(g_network_weights_map[0] + 0);
    onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D_array.format |= AI_FMT_FLAG_CONST;
    onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D_array.data = AI_PTR(g_network_weights_map[0] + 4);
    onnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Divonnx_tf_prefix__model_blocks_0_blocks_0_0_pw_Constant_4D_array.data_start = AI_PTR(g_network_weights_map[0] + 4);
    conv2d_1_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_1_weights_array.data = AI_PTR(g_network_weights_map[0] + 8);
    conv2d_1_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 8);
    conv2d_1_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_1_bias_array.data = AI_PTR(g_network_weights_map[0] + 452);
    conv2d_1_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 452);
    conv2d_4_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_4_weights_array.data = AI_PTR(g_network_weights_map[0] + 464);
    conv2d_4_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 464);
    conv2d_4_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_4_bias_array.data = AI_PTR(g_network_weights_map[0] + 1032);
    conv2d_4_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 1032);
    conv2d_5_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_5_weights_array.data = AI_PTR(g_network_weights_map[0] + 1116);
    conv2d_5_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 1116);
    conv2d_5_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_5_bias_array.data = AI_PTR(g_network_weights_map[0] + 1560);
    conv2d_5_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 1560);
    conv2d_8_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_8_weights_array.data = AI_PTR(g_network_weights_map[0] + 1644);
    conv2d_8_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 1644);
    conv2d_8_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_8_bias_array.data = AI_PTR(g_network_weights_map[0] + 1836);
    conv2d_8_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 1836);
    conv2d_9_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_9_weights_array.data = AI_PTR(g_network_weights_map[0] + 1920);
    conv2d_9_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 1920);
    conv2d_9_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_9_bias_array.data = AI_PTR(g_network_weights_map[0] + 2132);
    conv2d_9_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 2132);
    conv2d_10_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_10_weights_array.data = AI_PTR(g_network_weights_map[0] + 2172);
    conv2d_10_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 2172);
    conv2d_10_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_10_bias_array.data = AI_PTR(g_network_weights_map[0] + 2772);
    conv2d_10_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 2772);
    conv2d_13_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_13_weights_array.data = AI_PTR(g_network_weights_map[0] + 3012);
    conv2d_13_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 3012);
    conv2d_13_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_13_bias_array.data = AI_PTR(g_network_weights_map[0] + 3552);
    conv2d_13_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 3552);
    conv2d_14_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_14_weights_array.data = AI_PTR(g_network_weights_map[0] + 3792);
    conv2d_14_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 3792);
    conv2d_14_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_14_bias_array.data = AI_PTR(g_network_weights_map[0] + 4692);
    conv2d_14_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 4692);
    conv2d_15_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_15_weights_array.data = AI_PTR(g_network_weights_map[0] + 4752);
    conv2d_15_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 4752);
    conv2d_15_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_15_bias_array.data = AI_PTR(g_network_weights_map[0] + 6104);
    conv2d_15_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 6104);
    conv2d_18_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_18_weights_array.data = AI_PTR(g_network_weights_map[0] + 6464);
    conv2d_18_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 6464);
    conv2d_18_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_18_bias_array.data = AI_PTR(g_network_weights_map[0] + 7276);
    conv2d_18_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 7276);
    conv2d_19_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_19_weights_array.data = AI_PTR(g_network_weights_map[0] + 7636);
    conv2d_19_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 7636);
    conv2d_19_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_19_bias_array.data = AI_PTR(g_network_weights_map[0] + 8988);
    conv2d_19_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 8988);
    conv2d_21_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_21_weights_array.data = AI_PTR(g_network_weights_map[0] + 9048);
    conv2d_21_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 9048);
    conv2d_21_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_21_bias_array.data = AI_PTR(g_network_weights_map[0] + 10400);
    conv2d_21_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 10400);
    conv2d_24_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_24_weights_array.data = AI_PTR(g_network_weights_map[0] + 10760);
    conv2d_24_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 10760);
    conv2d_24_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_24_bias_array.data = AI_PTR(g_network_weights_map[0] + 11572);
    conv2d_24_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 11572);
    conv2d_25_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_25_weights_array.data = AI_PTR(g_network_weights_map[0] + 11932);
    conv2d_25_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 11932);
    conv2d_25_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_25_bias_array.data = AI_PTR(g_network_weights_map[0] + 13824);
    conv2d_25_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 13824);
    conv2d_26_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_26_weights_array.data = AI_PTR(g_network_weights_map[0] + 13908);
    conv2d_26_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 13908);
    conv2d_26_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_26_bias_array.data = AI_PTR(g_network_weights_map[0] + 16556);
    conv2d_26_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 16556);
    conv2d_29_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_29_weights_array.data = AI_PTR(g_network_weights_map[0] + 17060);
    conv2d_29_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 17060);
    conv2d_29_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_29_bias_array.data = AI_PTR(g_network_weights_map[0] + 18196);
    conv2d_29_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 18196);
    conv2d_30_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_30_weights_array.data = AI_PTR(g_network_weights_map[0] + 18700);
    conv2d_30_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 18700);
    conv2d_30_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_30_bias_array.data = AI_PTR(g_network_weights_map[0] + 21348);
    conv2d_30_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 21348);
    conv2d_32_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_32_weights_array.data = AI_PTR(g_network_weights_map[0] + 21432);
    conv2d_32_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 21432);
    conv2d_32_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_32_bias_array.data = AI_PTR(g_network_weights_map[0] + 24080);
    conv2d_32_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 24080);
    conv2d_35_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_35_weights_array.data = AI_PTR(g_network_weights_map[0] + 24584);
    conv2d_35_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 24584);
    conv2d_35_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_35_bias_array.data = AI_PTR(g_network_weights_map[0] + 25720);
    conv2d_35_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 25720);
    conv2d_36_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_36_weights_array.data = AI_PTR(g_network_weights_map[0] + 26224);
    conv2d_36_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 26224);
    conv2d_36_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_36_bias_array.data = AI_PTR(g_network_weights_map[0] + 28872);
    conv2d_36_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 28872);
    conv2d_38_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_38_weights_array.data = AI_PTR(g_network_weights_map[0] + 28956);
    conv2d_38_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 28956);
    conv2d_38_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_38_bias_array.data = AI_PTR(g_network_weights_map[0] + 31604);
    conv2d_38_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 31604);
    conv2d_41_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_41_weights_array.data = AI_PTR(g_network_weights_map[0] + 32108);
    conv2d_41_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 32108);
    conv2d_41_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_41_bias_array.data = AI_PTR(g_network_weights_map[0] + 33244);
    conv2d_41_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 33244);
    conv2d_42_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_42_weights_array.data = AI_PTR(g_network_weights_map[0] + 33748);
    conv2d_42_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 33748);
    conv2d_42_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_42_bias_array.data = AI_PTR(g_network_weights_map[0] + 39040);
    conv2d_42_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 39040);
    conv2d_43_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_43_weights_array.data = AI_PTR(g_network_weights_map[0] + 39208);
    conv2d_43_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 39208);
    conv2d_43_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_43_bias_array.data = AI_PTR(g_network_weights_map[0] + 49792);
    conv2d_43_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 49792);
    conv2d_46_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_46_weights_array.data = AI_PTR(g_network_weights_map[0] + 50800);
    conv2d_46_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 50800);
    conv2d_46_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_46_bias_array.data = AI_PTR(g_network_weights_map[0] + 53068);
    conv2d_46_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 53068);
    conv2d_47_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_47_weights_array.data = AI_PTR(g_network_weights_map[0] + 54076);
    conv2d_47_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 54076);
    conv2d_47_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_47_bias_array.data = AI_PTR(g_network_weights_map[0] + 64660);
    conv2d_47_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 64660);
    conv2d_49_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_49_weights_array.data = AI_PTR(g_network_weights_map[0] + 64828);
    conv2d_49_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 64828);
    conv2d_49_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_49_bias_array.data = AI_PTR(g_network_weights_map[0] + 75412);
    conv2d_49_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 75412);
    conv2d_52_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_52_weights_array.data = AI_PTR(g_network_weights_map[0] + 76420);
    conv2d_52_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 76420);
    conv2d_52_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_52_bias_array.data = AI_PTR(g_network_weights_map[0] + 78688);
    conv2d_52_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 78688);
    conv2d_53_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_53_weights_array.data = AI_PTR(g_network_weights_map[0] + 79696);
    conv2d_53_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 79696);
    conv2d_53_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_53_bias_array.data = AI_PTR(g_network_weights_map[0] + 90280);
    conv2d_53_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 90280);
    conv2d_55_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_55_weights_array.data = AI_PTR(g_network_weights_map[0] + 90448);
    conv2d_55_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 90448);
    conv2d_55_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_55_bias_array.data = AI_PTR(g_network_weights_map[0] + 101032);
    conv2d_55_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 101032);
    conv2d_58_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_58_weights_array.data = AI_PTR(g_network_weights_map[0] + 102040);
    conv2d_58_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 102040);
    conv2d_58_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_58_bias_array.data = AI_PTR(g_network_weights_map[0] + 104308);
    conv2d_58_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 104308);
    conv2d_59_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_59_weights_array.data = AI_PTR(g_network_weights_map[0] + 105316);
    conv2d_59_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 105316);
    conv2d_59_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_59_bias_array.data = AI_PTR(g_network_weights_map[0] + 115900);
    conv2d_59_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 115900);
    conv2d_61_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_61_weights_array.data = AI_PTR(g_network_weights_map[0] + 116068);
    conv2d_61_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 116068);
    conv2d_61_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_61_bias_array.data = AI_PTR(g_network_weights_map[0] + 126652);
    conv2d_61_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 126652);
    conv2d_64_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_64_weights_array.data = AI_PTR(g_network_weights_map[0] + 127660);
    conv2d_64_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 127660);
    conv2d_64_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_64_bias_array.data = AI_PTR(g_network_weights_map[0] + 129928);
    conv2d_64_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 129928);
    conv2d_65_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_65_weights_array.data = AI_PTR(g_network_weights_map[0] + 130936);
    conv2d_65_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 130936);
    conv2d_65_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_65_bias_array.data = AI_PTR(g_network_weights_map[0] + 146812);
    conv2d_65_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 146812);
    conv2d_66_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_66_weights_array.data = AI_PTR(g_network_weights_map[0] + 147064);
    conv2d_66_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 147064);
    conv2d_66_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_66_bias_array.data = AI_PTR(g_network_weights_map[0] + 170880);
    conv2d_66_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 170880);
    conv2d_69_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_69_weights_array.data = AI_PTR(g_network_weights_map[0] + 172392);
    conv2d_69_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 172392);
    conv2d_69_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_69_bias_array.data = AI_PTR(g_network_weights_map[0] + 175796);
    conv2d_69_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 175796);
    conv2d_70_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_70_weights_array.data = AI_PTR(g_network_weights_map[0] + 177308);
    conv2d_70_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 177308);
    conv2d_70_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_70_bias_array.data = AI_PTR(g_network_weights_map[0] + 201124);
    conv2d_70_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 201124);
    conv2d_72_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_72_weights_array.data = AI_PTR(g_network_weights_map[0] + 201376);
    conv2d_72_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 201376);
    conv2d_72_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_72_bias_array.data = AI_PTR(g_network_weights_map[0] + 225192);
    conv2d_72_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 225192);
    conv2d_75_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_75_weights_array.data = AI_PTR(g_network_weights_map[0] + 226704);
    conv2d_75_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 226704);
    conv2d_75_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_75_bias_array.data = AI_PTR(g_network_weights_map[0] + 230108);
    conv2d_75_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 230108);
    conv2d_76_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_76_weights_array.data = AI_PTR(g_network_weights_map[0] + 231620);
    conv2d_76_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 231620);
    conv2d_76_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_76_bias_array.data = AI_PTR(g_network_weights_map[0] + 255436);
    conv2d_76_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 255436);
    conv2d_78_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_78_weights_array.data = AI_PTR(g_network_weights_map[0] + 255688);
    conv2d_78_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 255688);
    conv2d_78_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_78_bias_array.data = AI_PTR(g_network_weights_map[0] + 279504);
    conv2d_78_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 279504);
    conv2d_81_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_81_weights_array.data = AI_PTR(g_network_weights_map[0] + 281016);
    conv2d_81_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 281016);
    conv2d_81_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_81_bias_array.data = AI_PTR(g_network_weights_map[0] + 284420);
    conv2d_81_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 284420);
    conv2d_82_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_82_weights_array.data = AI_PTR(g_network_weights_map[0] + 285932);
    conv2d_82_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 285932);
    conv2d_82_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_82_bias_array.data = AI_PTR(g_network_weights_map[0] + 325624);
    conv2d_82_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 325624);
    conv2d_83_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_83_weights_array.data = AI_PTR(g_network_weights_map[0] + 326044);
    conv2d_83_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 326044);
    conv2d_83_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_83_bias_array.data = AI_PTR(g_network_weights_map[0] + 392196);
    conv2d_83_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 392196);
    conv2d_86_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_86_weights_array.data = AI_PTR(g_network_weights_map[0] + 394716);
    conv2d_86_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 394716);
    conv2d_86_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_86_bias_array.data = AI_PTR(g_network_weights_map[0] + 400388);
    conv2d_86_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 400388);
    conv2d_87_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_87_weights_array.data = AI_PTR(g_network_weights_map[0] + 402908);
    conv2d_87_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 402908);
    conv2d_87_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_87_bias_array.data = AI_PTR(g_network_weights_map[0] + 469060);
    conv2d_87_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 469060);
    conv2d_89_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_89_weights_array.data = AI_PTR(g_network_weights_map[0] + 469480);
    conv2d_89_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 469480);
    conv2d_89_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_89_bias_array.data = AI_PTR(g_network_weights_map[0] + 535632);
    conv2d_89_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 535632);
    conv2d_92_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_92_weights_array.data = AI_PTR(g_network_weights_map[0] + 538152);
    conv2d_92_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 538152);
    conv2d_92_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_92_bias_array.data = AI_PTR(g_network_weights_map[0] + 543824);
    conv2d_92_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 543824);
    conv2d_93_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_93_weights_array.data = AI_PTR(g_network_weights_map[0] + 546344);
    conv2d_93_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 546344);
    conv2d_93_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_93_bias_array.data = AI_PTR(g_network_weights_map[0] + 612496);
    conv2d_93_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 612496);
    conv2d_95_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_95_weights_array.data = AI_PTR(g_network_weights_map[0] + 612916);
    conv2d_95_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 612916);
    conv2d_95_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_95_bias_array.data = AI_PTR(g_network_weights_map[0] + 679068);
    conv2d_95_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 679068);
    conv2d_98_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_98_weights_array.data = AI_PTR(g_network_weights_map[0] + 681588);
    conv2d_98_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 681588);
    conv2d_98_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_98_bias_array.data = AI_PTR(g_network_weights_map[0] + 687260);
    conv2d_98_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 687260);
    conv2d_99_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_99_weights_array.data = AI_PTR(g_network_weights_map[0] + 689780);
    conv2d_99_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 689780);
    conv2d_99_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_99_bias_array.data = AI_PTR(g_network_weights_map[0] + 822712);
    conv2d_99_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 822712);
    gemm_101_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_101_weights_array.data = AI_PTR(g_network_weights_map[0] + 823556);
    gemm_101_weights_array.data_start = AI_PTR(g_network_weights_map[0] + 823556);
    gemm_101_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_101_bias_array.data = AI_PTR(g_network_weights_map[0] + 844656);
    gemm_101_bias_array.data_start = AI_PTR(g_network_weights_map[0] + 844656);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_WEIGHTS);
  return false;
}


/**  PUBLIC APIs SECTION  *****************************************************/



AI_DEPRECATED
AI_API_ENTRY
ai_bool ai_network_get_info(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_NETWORK_MODEL_NAME,
      .model_signature   = AI_NETWORK_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 155056037,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .params            = AI_STRUCT_INIT,
      .activations       = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0x1c4901a8,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}



AI_API_ENTRY
ai_bool ai_network_get_report(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_NETWORK_MODEL_NAME,
      .model_signature   = AI_NETWORK_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 155056037,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .map_signature     = AI_MAGIC_SIGNATURE,
      .map_weights       = AI_STRUCT_INIT,
      .map_activations   = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0x1c4901a8,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}


AI_API_ENTRY
ai_error ai_network_get_error(ai_handle network)
{
  return ai_platform_network_get_error(network);
}


AI_API_ENTRY
ai_error ai_network_create(
  ai_handle* network, const ai_buffer* network_config)
{
  return ai_platform_network_create(
    network, network_config, 
    AI_CONTEXT_OBJ(&AI_NET_OBJ_INSTANCE),
    AI_TOOLS_API_VERSION_MAJOR, AI_TOOLS_API_VERSION_MINOR, AI_TOOLS_API_VERSION_MICRO);
}


AI_API_ENTRY
ai_error ai_network_create_and_init(
  ai_handle* network, const ai_handle activations[], const ai_handle weights[])
{
  ai_error err;
  ai_network_params params;

  err = ai_network_create(network, AI_NETWORK_DATA_CONFIG);
  if (err.type != AI_ERROR_NONE) {
    return err;
  }
  
  if (ai_network_data_params_get(&params) != true) {
    err = ai_network_get_error(*network);
    return err;
  }
#if defined(AI_NETWORK_DATA_ACTIVATIONS_COUNT)
  /* set the addresses of the activations buffers */
  for (ai_u16 idx=0; activations && idx<params.map_activations.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_activations, idx, activations[idx]);
  }
#endif
#if defined(AI_NETWORK_DATA_WEIGHTS_COUNT)
  /* set the addresses of the weight buffers */
  for (ai_u16 idx=0; weights && idx<params.map_weights.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_weights, idx, weights[idx]);
  }
#endif
  if (ai_network_init(*network, &params) != true) {
    err = ai_network_get_error(*network);
  }
  return err;
}


AI_API_ENTRY
ai_buffer* ai_network_inputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_inputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_buffer* ai_network_outputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_outputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_handle ai_network_destroy(ai_handle network)
{
  return ai_platform_network_destroy(network);
}


AI_API_ENTRY
ai_bool ai_network_init(
  ai_handle network, const ai_network_params* params)
{
  ai_network* net_ctx = AI_NETWORK_OBJ(ai_platform_network_init(network, params));
  ai_bool ok = true;

  if (!net_ctx) return false;
  ok &= network_configure_weights(net_ctx, params);
  ok &= network_configure_activations(net_ctx, params);

  ok &= ai_platform_network_post_init(network);

  return ok;
}


AI_API_ENTRY
ai_i32 ai_network_run(
  ai_handle network, const ai_buffer* input, ai_buffer* output)
{
  return ai_platform_network_process(network, input, output);
}


AI_API_ENTRY
ai_i32 ai_network_forward(ai_handle network, const ai_buffer* input)
{
  return ai_platform_network_process(network, input, NULL);
}



#undef AI_NETWORK_MODEL_SIGNATURE
#undef AI_NET_OBJ_INSTANCE
#undef AI_TOOLS_DATE_TIME
#undef AI_TOOLS_COMPILE_TIME

