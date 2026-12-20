# DS514: Obesity Prediction Project (Classification)
**การทำนายความเสี่ยงการเกิดภาวะโรคอ้วน (Obesity: BMI $\ge 30$) จากพฤติกรรมการบริโภคและการใช้ชีวิต**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1rK8W3_gEAutblS5H4shLfOuXUSi1CVqU)

---

## 1. ภาพรวมโครงงาน (Project Overview)

* **รายวิชา:** DS514 (Classification Project)
* **ชุดข้อมูล:** [UCI Estimation of Obesity Levels Based on Eating Habits and Physical Condition (ID: 544)](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition) — Palechor & Manotas (2019)
* **สมาชิกกลุ่ม:**
  * `69199160408` **บุญทิวา ฐิติอริยกุล**
  * `69199160423` **ศิรวิชญ์ เพชรลาย**

### บทนำและวัตถุประสงค์ (Introduction & Objectives)
ภาวะโรคอ้วน (Obesity) เป็นปัจจัยเสี่ยงสำคัญของโรคไม่ติดต่อเรื้อรัง (NCDs) เช่น โรคเบาหวานชนิดที่ 2 โรคหัวใจและหลอดเลือด และความดันโลหิตสูง โครงงานนี้จึงมุ่งพัฒนาและเปรียบเทียบประสิทธิภาพของโมเดล **Machine Learning (Binary Classification)** เพื่อทำนายความเสี่ยงภาวะโรคอ้วน (`Obesity`: $\text{BMI} \ge 30$) จากข้อมูลประวัติครอบครัว พฤติกรรมการบริโภคอาหาร และการใช้ชีวิตประจำวัน **โดยไม่ใช้ข้อมูลน้ำหนัก (`Weight`) และส่วนสูง (`Height`)** ในการคำนวณ เพื่อมุ่งเน้นการคัดกรองกลุ่มเสี่ยงเบื้องต้น (Health Screening) ที่ลดโอกาสคัดกรองตกหล่น (**False Negative**) ให้ต่ำที่สุด

---

## 2. รายละเอียดชุดข้อมูล (Data Dictionary)

* **ขนาดข้อมูล:** 2,111 แถว × 17 คอลัมน์ต้นฉบับ (16 Features + 1 Target) ไม่มีค่าสูญหาย (`Missing Values = 0`)
* **เป้าหมาย (Target):** แปลงจาก 7 ระดับ (`NObeyesdad`) เป็น **Binary Classification (`Obesity`)** โดยคำนวณจาก $\text{BMI} = \frac{\text{Weight}}{\text{Height}^2}$:
  * `0` (`No`: $\text{BMI} < 30$): **1,137 ราย (53.86%)**
  * `1` (`Yes`: $\text{BMI} \ge 30$): **974 ราย (46.14%)**

### ตัวแปรต้นฉบับ (Original Variables: 17 ตัวแปร)

| ลำดับ | ชื่อคอลัมน์ | ประเภทข้อมูล | คำอธิบาย | บทบาทในโมเดลสุดท้าย |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `Gender` | Categorical | เพศ (Male / Female) | ฟีเจอร์เทรน (One-Hot Encoding) |
| 2 | `Age` | Continuous | อายุ (14.00 – 61.00 ปี) | ฟีเจอร์เทรน |
| 3 | `Height` | Continuous | ส่วนสูง (เมตร) | **ถูกตัดออก** (ป้องกัน Target Leakage) |
| 4 | `Weight` | Continuous | น้ำหนักตัว (กิโลกรัม) | **ถูกตัดออก** (ป้องกัน Target Leakage) |
| 5 | `family_history_with_overweight` | Binary | ประวัติครอบครัวน้ำหนักเกิน (yes / no) | ฟีเจอร์เทรน (One-Hot Encoding) |
| 6 | `FAVC` | Binary | บริโภคอาหารแคลอรีสูงเป็นประจำ (yes / no) | ฟีเจอร์เทรน (One-Hot Encoding) |
| 7 | `FCVC` | Integer | ความถี่การรับประทานผัก (1 – 3) | ฟีเจอร์เทรน (แปลงเป็น `int`) |
| 8 | `NCP` | Integer | จำนวนมื้ออาหารหลักต่อวัน (1 – 4) | ฟีเจอร์เทรน (แปลงเป็น `int`) |
| 9 | `CAEC` | Categorical | การรับประทานอาหารว่างระหว่างมื้อ | ฟีเจอร์เทรน (One-Hot Encoding) |
| 10 | `SMOKE` | Binary | พฤติกรรมการสูบบุหรี่ (yes / no) | ฟีเจอร์เทรน (One-Hot Encoding) |
| 11 | `CH2O` | Integer | ปริมาณการดื่มน้ำต่อวัน (1 – 3) | ฟีเจอร์เทรน (แปลงเป็น `int`) |
| 12 | `SCC` | Binary | การติดตามปริมาณแคลอรีต่อวัน (yes / no) | ฟีเจอร์เทรน (One-Hot Encoding) |
| 13 | `FAF` | Integer | ความถี่การออกกำลังกายต่อสัปดาห์ (0 – 3) | ฟีเจอร์เทรน (แปลงเป็น `int`) |
| 14 | `TUE` | Integer | ระยะเวลาใช้อุปกรณ์เทคโนโลยีต่อวัน (0 – 2) | ฟีเจอร์เทรน (แปลงเป็น `int`) |
| 15 | `CALC` | Categorical | ความถี่การดื่มแอลกอฮอล์ | ฟีเจอร์เทรน (One-Hot Encoding) |
| 16 | `MTRANS` | Categorical | ยานพาหนะหลักที่ใช้เดินทาง | ฟีเจอร์เทรน (One-Hot Encoding) |
| 17 | `NObeyesdad` | Categorical | ระดับภาวะน้ำหนักดั้งเดิม (7 ระดับ) | **ถูกตัดออก** ทันทีหลังสร้าง Target |

### ตัวแปรที่สร้างเพิ่มเติม (Feature & Target Engineering)

| ลำดับ | ชื่อคอลัมน์ | ประเภทข้อมูล | คำอธิบาย | บทบาทในการทดลอง |
| :---: | :--- | :--- | :--- | :--- |
| 18 | `BMI` | Continuous | คำนวณจาก $\text{Weight} / \text{Height}^2$ | ใช้สร้างคลาสเป้าหมายเท่านั้น (**ถูกตัดออกจากฟีเจอร์**) |
| 19 | `Obesity` | Binary (`0`/`1`) | `0` = Non-Obese (53.86%), `1` = Obese (46.14%) | **ตัวแปรเป้าหมายหลัก (Target)** |
| 20 | Categorical Dummies | Binary (`0`/`1`) | สร้างจาก `pd.get_dummies(drop_first=True)` | ฟีเจอร์นำเข้าสำหรับโมเดลเชิงเส้นและต้นไม้ตัดสินใจ |

---

## 3. ขั้นตอนการดำเนินงาน (Methodology & Workflow)

1. **L0 — Data Loading, Exploration & Cleaning:** โหลดข้อมูลจาก `ucimlrepo` (ID: 544), ตรวจสอบค่าสูญหาย, สร้าง Target `Obesity`, แปลงชนิดข้อมูล (`category`, `int`) และวิเคราะห์การกระจายตัวด้วย Countplot และ 100% Stacked Bar Chart
2. **L9 (L9.1–L9.2) — Logistic Regression & L2 Regularization:** สร้างโมเดล Unregularized `LogisticRegression(penalty=None)` เทียบกับ Baseline Accuracy (`53.86%`), วิเคราะห์ Recall / False Negative Rate และทดลองปรับค่า `C` (`0.01`, `0.1`, `1.0`, `10.0`, `100.0`)
3. **L10 — Decision Tree Exploration:** เข้ารหัสข้อมูลด้วย One-Hot Encoding, ตรวจสอบกฎการตัดสินใจผ่าน `export_text` และศึกษาแนวโน้ม Accuracy ตามค่า `max_depth` (`1–20`) และ `min_samples_leaf` (`1–21`)
4. **L11.1 — Data Splitting & Multi-Seed Stability:** แบ่งข้อมูล Train/Test (70/30) กรณีลบเฉพาะ `BMI` เพื่อเปรียบเทียบ Ridge, Lasso (L1) และ Decision Tree พร้อมทดสอบความเสถียรของ Hyperparameters ข้าม 5 Random Seeds (`42`, `100`, `2023`, `777`, `999`)
5. **L11.2 — Data Leakage Analysis & Audit:** ทดสอบ Scaling Leakage (`StandardScaler`) และ Feature Selection Leakage (`SelectKBest`) ระหว่างวิธี Contaminated กับ Safe `Pipeline` บน Stratified 70/15/15 จากนั้นตรวจสอบและลบ Target Leakage (`Weight`, `Height`, `BMI`) แล้วประเมินซ้ำ
6. **L12 — Hold-out Split, Cross-Validation & GridSearchCV:** ประเมินโมเดลบนข้อมูลสะอาด (ไม่มี `Weight`, `Height`) ด้วย 2-Way Split (70/30), 3-Way Split (70/15/15), `StratifiedKFold` (`K=5`, `K=10`) และปรับจูน Hyperparameters ด้วย `GridSearchCV` (80/20 Split, 5-Fold Stratified CV, `scoring='f1'`)

---

## 4. สรุปผลการทดลอง (Key Experimental Results)

### 4.1 ผลกระทบของการจัดการ Target Leakage (L11.1 vs L11.2)
* **ก่อนตัด `Weight` และ `Height` (L11.1):** โมเดลให้ Test Accuracy สูงผิดปกติถึง **96.69% – 99.05%** เนื่องจากเกิดภาวะ **Target Leakage** เพราะค่าเป้าหมายคำนวณจาก `Weight` และ `Height` โดยตรง
* **หลังตัด `Weight` และ `Height` ออก (L11.2):** บนชุดข้อมูล Stratified 70/15/15 โมเดล Decision Tree (`max_depth=14`, `min_samples_leaf=10`) ให้ค่า **Test Accuracy = 84.54%** (Gap ระหว่าง Train–Test = **6.25%**) สะท้อนความสามารถจริงในการทำนายจากปัจจัยด้านพฤติกรรม

### 4.2 ผลการประเมินด้วย Stratified K-Fold Cross-Validation (`K=5` vs `K=10`) — L12 (3)
*(พารามิเตอร์ตั้งต้น: Logistic Regression `C=1.0` ใน Safe `Pipeline` vs Decision Tree `max_depth=5`, `min_samples_leaf=5`)*

| Model | K-Folds | Accuracy (Mean ± SD) | Precision (Mean ± SD) | Recall (Mean ± SD) | F1-Score (Mean ± SD) | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | K = 5 | 78.87% ± 1.71% | 75.59% ± 2.84% | **80.36% ± 2.74%** | **77.84% ± 1.65%** | 0.0882s |
| **Decision Tree** | K = 5 | **79.68% ± 2.18%** | **81.94% ± 3.31%** | 72.18% ± 4.91% | 76.62% ± 2.86% | **0.0448s** |
| **Logistic Regression** | K = 10 | 78.68% ± 2.84% | 75.43% ± 3.80% | **80.17% ± 4.21%** | **77.63% ± 2.80%** | 0.1460s |
| **Decision Tree** | K = 10 | **79.73% ± 3.16%** | **81.89% ± 4.65%** | 72.37% ± 5.29% | 76.70% ± 3.80% | **0.0725s** |

### 4.3 ผลการปรับจูน Hyperparameters ด้วย GridSearchCV (80/20 Split, 5-Fold Stratified CV, `scoring='f1'`) — L12 (4)

| Model | Best Parameters | Test Accuracy | Test Recall | Test F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **Logistic Regression (Tuned — Safe Pipeline)** | `{'lr__C': 0.01, 'lr__penalty': 'l2'}` | 77.07% | **91.79%** | 78.68% |
| **Decision Tree (Tuned)** | `{'max_depth': 12, 'min_samples_leaf': 1}` | **84.63%** | 83.08% | **83.29%** |

---

## 5. ข้อสรุปและการเลือกโมเดล (Final Conclusion & Key Takeaways)

### ข้อสรุปในการเลือกโมเดล
* **งานคัดกรองกลุ่มเสี่ยงด่านแรก (Health Screening):** เลือก **Logistic Regression (Safe Pipeline)** เป็นโมเดลหลัก เนื่องจากให้ **Recall สูงกว่าทั้งก่อนจูน** (`80.17% ± 4.21%` ที่ `K=10` พร้อม SD ต่ำกว่าทุกเกณฑ์) **และหลังจูนด้วย GridSearchCV** (Test Recall พุ่งสูงถึง **91.79%**) ช่วยลดโอกาสคัดกรองผู้มีภาวะโรคอ้วนตกหล่น (**False Negative**) ได้ดีที่สุด
* **งานที่ต้องการความสมดุลและการตีความกฎ:** เลือก **Decision Tree (Tuned)** เป็นโมเดลทางเลือก เนื่องจากหลังจูนด้วย `GridSearchCV` สามารถทำ **Test F1-Score ได้สูงกว่าที่ 83.29%** (Test Accuracy **84.63%**) และสามารถตีความเงื่อนไขการตัดสินใจได้ง่าย

### Key Takeaways
1. **Most Surprising Result:** การตัดตัวแปร Target Leakage (`Weight`, `Height`, `BMI`) ทำให้ Test Accuracy ลดจากเกือบ `100%` ลงมาสู่ระดับที่ใช้งานได้จริง (`84.54%`) และหลังทำ `GridSearchCV` พบ Trade-off ชัดเจนระหว่าง **Logistic Regression (Tuned)** ที่เด่นด้าน **Test Recall (91.79%)** กับ **Decision Tree (Tuned)** ที่เด่นด้าน **Test F1-Score (83.29%)**
2. **One Thing Now Done Differently:** เปลี่ยนจากการดูเพียง Accuracy รวม มาพิจารณา **Recall** คู่กับ **F1-Score** และ **Baseline**, ตรวจสอบ `ConvergenceWarning`, วาง Safe `Pipeline` (`StandardScaler` + `max_iter=1000`), ตัด Target Leakage ตั้งแต่ต้น และใช้ `GridSearchCV` ภายใน Stratified K-Fold CV
3. **Trust in Final Test Score:** ผลช่วง `L11.1` เชื่อถือได้ต่ำเนื่องจากยังมี `Weight` และ `Height` ส่วนผลช่วง `L11.2–L12` เชื่อถือได้ในระดับสูง เพราะตัด Target Leakage ออกและใช้ Safe `Pipeline` แล้ว (ข้อควรระวังที่เหลือคือการทำ `pd.get_dummies` ก่อนแบ่ง Train/Test)
4. **Next Steps With More Time:** ย้าย One-Hot Encoding เข้าไปใน `ColumnTransformer` ภายใน `Pipeline`, ยกระดับไปใช้ **Nested Cross-Validation**, ปรับ **Decision Threshold** ให้เหมาะกับนโยบายคัดกรอง และทดลองโมเดลกลุ่ม Ensemble (เช่น Random Forest หรือ Gradient Boosting)

---

## 6. การแบ่งหน้าที่และความรับผิดชอบภายในกลุ่ม (Team Roles & Contributions)

| ขั้นตอน / หัวข้อ | รายละเอียดงานหลัก | ผู้รับผิดชอบ |
| :--- | :--- | :---: |
| **L0: Data Loading, Exploration & Cleaning** | โหลดข้อมูล UCI ID 544, ตรวจสอบ Missing, สร้าง Target `Obesity`, แปลงชนิดข้อมูล และสร้างกราฟ EDA | ศิรวิชญ์ |
| **L9 (L9.1–L9.2): Logistic Regression & L2** | เทรน Unregularized Logistic Regression, วัด Baseline/Recall/FN และจูน L2 Regularization (`C = 0.01–100.0`) | ศิรวิชญ์ |
| **L10: Decision Tree Exploration** | One-Hot Encoding, ตรวจสอบกฎต้นไม้ด้วย `export_text` และพล็อตแนวโน้ม `max_depth` / `min_samples_leaf` | ศิรวิชญ์ |
| **L11.1: Data Splitting & Multi-Seed Stability** | แบ่ง Train/Test (70/30), เทียบ Ridge / Lasso / Decision Tree และทดสอบเสถียรภาพข้าม 5 Random Seeds | ศิรวิชญ์ |
| **L11.2: Data Leakage Analysis & Audit** | แบ่ง Stratified 70/15/15, ทดสอบ Scaling & Feature Selection Leakage, ตัด `Weight`/`Height` และเทียบ Confusion Matrix | บุญทิวา |
| **L12: Cross-Validation & GridSearchCV** | เทียบ 2-Way/3-Way Split, `StratifiedKFold` (`K=5`, `K=10`) พร้อม Mean ± SD/Runtime และปรับจูนด้วย `GridSearchCV` | บุญทิวา |
| **Summary & Documentation** | สรุป Final Conclusion, Key Takeaways และตรวจสอบความสมบูรณ์ของรายงาน | ร่วมกัน (บุญทิวา, ศิรวิชญ์) |

* **ศิรวิชญ์ เพชรลาย (`69199160423`) — สัดส่วน 50%:** รับผิดชอบ `L0`, `L9 (L9.1–L9.2)`, `L10`, `L11.1` และร่วมจัดทำส่วนสรุปผล
* **บุญทิวา ฐิติอริยกุล (`69199160408`) — สัดส่วน 50%:** รับผิดชอบ `L11.2`, `L12` (รวม `GridSearchCV`) และร่วมจัดทำส่วนสรุปผล

---

## 7. วิธีรันโค้ด (How to Run)

สามารถเปิดรันได้ทันทีผ่านปุ่ม **Open In Colab** ด้านบน หรือรันในเครื่องด้วย Python 3 โดยติดตั้งไลบรารีที่จำเป็นดังนี้:

```bash
pip install ucimlrepo pandas numpy scikit-learn matplotlib seaborn
```
