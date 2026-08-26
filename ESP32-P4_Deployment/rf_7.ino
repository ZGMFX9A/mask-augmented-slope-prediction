// ============================================================
// rf_before_deploy.ino —— 7 特征版（ESP32-P4 / Arduino）
// 修改点（相对旧 8 特征版）：
// [1] 8→7 特征；[2] 统一入口 opt_predict（内部标准化 + -1 哨兵）；
// [3] 单次计时（每条样本测一次，冷缓存，贴近真实逐个到达）；
// [4] Flash Footprint = getSketchSize；RAM Consumption = _data/_bss
//     链接符号（weak 声明，符号缺失时回退取编译输出）；
// [5] FS<1 阈值分类 + 按 FS 区间误差分布（R2-10）；
// [6] 其余逻辑（双核、LittleFS、CSV 逐行）不变。
// 注意：将 rf_model_before.h 复制到本 sketch 目录后再编译。
// ============================================================
#include "rf_model_before.h"
#include <LittleFS.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_timer.h"
#include <math.h>

#define N_RAW_FEATURES  7
#define SERIAL_BAUD     115200

static_assert(RF_N_RAW_FEATURES == N_RAW_FEATURES, "特征数不匹配");

extern "C" {
    extern uint8_t _data_start[]   __attribute__((weak));
    extern uint8_t _data_end[]     __attribute__((weak));
    extern uint8_t _bss_start[]    __attribute__((weak));
    extern uint8_t _bss_end[]      __attribute__((weak));
    extern uint8_t __data_start[]  __attribute__((weak));
    extern uint8_t __data_end[]    __attribute__((weak));
    extern uint8_t __bss_start[]   __attribute__((weak));
    extern uint8_t __bss_end[]     __attribute__((weak));
}

struct InferenceData {
    float raw_features[N_RAW_FEATURES];
    float prediction;
    uint32_t elapsed_us;
};

InferenceData inferData;
TaskHandle_t inferenceTaskHandle = NULL;
TaskHandle_t mainTaskHandle = NULL;

File dataFile;
int lineCount = 0;

unsigned long totalInferenceTime = 0;
unsigned long n_samples = 0;
double sum_time2 = 0.0;
double sum_y = 0.0, sum_y2 = 0.0;
double sum_squared_error = 0.0;
double sum_absolute_error = 0.0;
double sum_absolute_percentage_error = 0.0;
bool finished = false;

unsigned long tp_cnt = 0, tn_cnt = 0, fp_cnt = 0, fn_cnt = 0;
unsigned long band_n[4]  = {0, 0, 0, 0};
double band_ae[4]        = {0, 0, 0, 0};
double band_ae2[4]       = {0, 0, 0, 0};
float  band_maxae[4]     = {0, 0, 0, 0};

bool parseCSVLine(const String &line, float *features, float *actual) {
    int idx = 0, start = 0, commaPos;
    while ((commaPos = line.indexOf(',', start)) != -1 && idx < N_RAW_FEATURES) {
        features[idx++] = line.substring(start, commaPos).toDouble();
        start = commaPos + 1;
    }
    if (start < line.length() && idx == N_RAW_FEATURES) {
        *actual = line.substring(start).toFloat();
        return true;
    }
    return false;
}

// ========== 推理任务（Core 1）：单次计时 ==========
void inferenceTask(void *pvParameters) {
    while (1) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        uint64_t start = esp_timer_get_time();
        float pred = opt_predict(inferData.raw_features);
        uint64_t end = esp_timer_get_time();
        inferData.prediction = pred;
        inferData.elapsed_us = (uint32_t)(end - start);
        xTaskNotifyGive(mainTaskHandle);
    }
}

void setup() {
    Serial.begin(SERIAL_BAUD);
    delay(1000);
    Serial.println("\n\nESP32-P4 RF(Before) 边坡预测系统启动 - 7特征(深度截断)");

    Serial.printf("CPU 频率: %u MHz\n", ESP.getCpuFreqMHz());
    Serial.printf("Flash 芯片容量: %u KB | PSRAM 容量: %u KB\n",
                  ESP.getFlashChipSize() / 1024, ESP.getPsramSize() / 1024);

    // ===== 资源占用 =====
    Serial.println("---- 资源占用 ----");
    Serial.printf("Flash Footprint (固件镜像 getSketchSize): %u KB\n",
                  ESP.getSketchSize() / 1024);

    uint32_t data_bytes = 0, bss_bytes = 0;
    bool sym_ok = false;
    if ((uintptr_t)_data_start != 0 && (uintptr_t)_data_end != 0 &&
        (uintptr_t)_bss_start != 0 && (uintptr_t)_bss_end != 0) {
        data_bytes = (uint32_t)(_data_end - _data_start);
        bss_bytes  = (uint32_t)(_bss_end - _bss_start);
        sym_ok = true;
    } else if ((uintptr_t)__data_start != 0 && (uintptr_t)__data_end != 0 &&
               (uintptr_t)__bss_start != 0 && (uintptr_t)__bss_end != 0) {
        data_bytes = (uint32_t)(__data_end - __data_start);
        bss_bytes  = (uint32_t)(__bss_end - __bss_start);
        sym_ok = true;
    }
    if (sym_ok) {
        Serial.printf("RAM Consumption (静态 .data+.bss): %u KB  ( .data %u KB + .bss %u KB )\n",
                      (data_bytes + bss_bytes) / 1024, data_bytes / 1024, bss_bytes / 1024);
    } else {
        Serial.println("RAM Consumption (静态): 本核心未导出 _data/_bss 链接符号，"
                       "请取编译输出 'Global variables use ... bytes'（逐模型记录）");
    }
#ifdef RF_TOTAL_NODES
    Serial.printf("模型数组规模: %u 节点 × 13B ≈ %u KB（位于 .data）\n",
                  (unsigned)RF_TOTAL_NODES, (unsigned)(RF_TOTAL_NODES * 13 / 1024));
#endif
#ifdef RF_MAX_DEPTH
    Serial.printf("RF 深度截断: < %d\n", RF_MAX_DEPTH);
#endif
    Serial.printf("运行时堆: 总 %u KB | 空闲 %u KB | 最大可分配 %u KB\n",
                  ESP.getHeapSize() / 1024, ESP.getFreeHeap() / 1024, ESP.getMaxAllocHeap() / 1024);
    Serial.printf("PSRAM: 空闲 %u KB\n", ESP.getFreePsram() / 1024);

    mainTaskHandle = xTaskGetCurrentTaskHandle();
    xTaskCreatePinnedToCore(inferenceTask, "Inference", 8192, NULL, 1, &inferenceTaskHandle, 1);

    if (!LittleFS.begin(false)) {
        Serial.println("LittleFS 挂载失败，尝试格式化...");
        if (!LittleFS.begin(true)) {
            Serial.println("格式化失败！请检查分区方案。");
            while (1) delay(1000);
        }
    }
    Serial.println("LittleFS 挂载成功");

    dataFile = LittleFS.open("/data-1.csv", "r");
    if (!dataFile) {
        Serial.println("错误：找不到 /data-1.csv（7 特征 + FS，PWPR 列=-1）");
        while (1) delay(1000);
    }
    String header = dataFile.readStringUntil('\n');
    header.trim();
    Serial.println("CSV 标题: " + header);
    Serial.println("开始逐行预测...\n");
}

void loop() {
    if (finished) { delay(1000); return; }

    if (!dataFile.available()) {
        dataFile.close();
        if (n_samples > 0) {
            float mse = sum_squared_error / n_samples;
            float rmse = sqrt(mse);
            float mae = sum_absolute_error / n_samples;
            double y_mean = sum_y / n_samples;
            double ss_tot = sum_y2 - n_samples * y_mean * y_mean;
            float r2 = (ss_tot > 1e-9) ? (1.0f - (float)(sum_squared_error / ss_tot)) : 0.0f;
            float mape = (sum_absolute_percentage_error / n_samples) * 100.0f;

            double t_mean = totalInferenceTime / (double)n_samples;
            double t_var  = sum_time2 / n_samples - t_mean * t_mean;
            double t_std  = (t_var > 0) ? sqrt(t_var) : 0.0;

            Serial.println("\n==================== 评估结果 ====================");
            Serial.println("样本总数: " + String(n_samples));
            Serial.println("MSE  = " + String(mse, 6));
            Serial.println("RMSE = " + String(rmse, 6));
            Serial.println("MAE  = " + String(mae, 6));
            Serial.println("R²   = " + String(r2, 6));
            Serial.println("MAPE = " + String(mape, 2) + "%");
            Serial.println("推理延迟: " + String(t_mean, 1) + " ± " + String(t_std, 1) +
                           " us (n=" + String(n_samples) + " 次单次推理)");
            Serial.println("（Flash Footprint 与 RAM Consumption 见启动信息“---- 资源占用 ----”段）");

            float tot  = (float)(tp_cnt + tn_cnt + fp_cnt + fn_cnt);
            float acc  = (tot > 0) ? (tp_cnt + tn_cnt) / tot : 0.0f;
            float prec = (tp_cnt + fp_cnt) ? tp_cnt / (float)(tp_cnt + fp_cnt) : 0.0f;
            float rec  = (tp_cnt + fn_cnt) ? tp_cnt / (float)(tp_cnt + fn_cnt) : 0.0f;
            float fnr  = (tp_cnt + fn_cnt) ? fn_cnt / (float)(tp_cnt + fn_cnt) : 0.0f;
            float f1   = (prec + rec > 1e-9f) ? 2.0f * prec * rec / (prec + rec) : 0.0f;

            Serial.println("\n---- 阈值分类（实际 FS<1 为不稳定，预测 FS<1 → 告警）----");
            Serial.printf("TP=%lu FP=%lu TN=%lu FN=%lu\n", tp_cnt, fp_cnt, tn_cnt, fn_cnt);
            Serial.printf("准确率=%.4f  召回率=%.4f  精确率=%.4f  F1=%.4f  假阴性率=%.4f\n",
                          acc, rec, prec, f1, fnr);

            Serial.println("---- 按实际 FS 区间的误差分布 ----");
            const char* band_names[4] = {"FS<1", "1≤FS<1.5", "1.5≤FS<2", "FS≥2"};
            for (int b = 0; b < 4; b++) {
                if (band_n[b] == 0) continue;
                float mae_b  = band_ae[b] / band_n[b];
                float rmse_b = sqrt(band_ae2[b] / band_n[b]);
                Serial.printf("%s: n=%lu  MAE=%.4f  RMSE=%.4f  max|err|=%.4f\n",
                              band_names[b], band_n[b], mae_b, rmse_b, band_maxae[b]);
            }

            Serial.printf("\n运行期间最小空闲堆: %u KB\n", ESP.getMinFreeHeap() / 1024);
            Serial.println("==================================================");
        } else {
            Serial.println("无有效样本，无法计算评估指标。");
        }
        finished = true;
        return;
    }

    String line = dataFile.readStringUntil('\n');
    line.trim();
    if (line.length() == 0) return;

    float raw[N_RAW_FEATURES];
    float actual;
    if (!parseCSVLine(line, raw, &actual)) {
        Serial.println("格式错误，跳过: " + line);
        return;
    }

    memcpy(inferData.raw_features, raw, sizeof(raw));
    xTaskNotifyGive(inferenceTaskHandle);
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

    float pred = inferData.prediction;
    uint32_t dt = inferData.elapsed_us;

    n_samples++;
    totalInferenceTime += dt;
    sum_time2 += (double)dt * dt;
    float err = pred - actual;
    sum_squared_error += err * err;
    sum_absolute_error += fabs(err);
    if (fabs(actual) > 1e-6) sum_absolute_percentage_error += fabs(err / actual);
    sum_y += actual;
    sum_y2 += actual * actual;

    bool actual_unstable = (actual < 1.0f);
    bool pred_unstable   = (pred < 1.0f);
    if (actual_unstable && pred_unstable) tp_cnt++;
    else if (actual_unstable)             fn_cnt++;
    else if (pred_unstable)               fp_cnt++;
    else                                  tn_cnt++;

    int band = (actual < 1.0f) ? 0 : (actual < 1.5f) ? 1 : (actual < 2.0f) ? 2 : 3;
    float ae = fabs(err);
    band_n[band]++;
    band_ae[band]  += ae;
    band_ae2[band] += (double)err * err;
    if (ae > band_maxae[band]) band_maxae[band] = ae;

    lineCount++;
    Serial.println("样本 #" + String(lineCount) +
                   " 预测=" + String(pred, 4) +
                   " 实际=" + String(actual, 4) +
                   " 耗时=" + String(dt) + "us");
}