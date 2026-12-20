# DS514: Obesity Prediction Project (Classification)
**การทำนายความเสี่ยงการเกิดภาวะโรคอ้วน (Obesity: $\text{BMI} \ge 30$) จากพฤติกรรมการบริโภคและการใช้ชีวิต**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1rK8W3_gEAutblS5H4shLfOuXUSi1CVqU)

**ผู้จัดทำ:**
* `69199160408` **บุญทิวา ฐิติอริยกุล**
* `69199160423` **ศิรวิชญ์ เพชรลาย**

---

## 📑 สารบัญ (Table of Contents)

1. [บทนำ (Introduction)](#1-introduction)
2. [วัตถุประสงค์ (Objectives)](#2-objectives)
3. [แหล่งที่มาของข้อมูล (Data Source)](#3-data-source)
4. [Data Dictionary](#4-data-dictionary)
5. [การวิเคราะห์ข้อมูลเชิงสำรวจ (EDA)](#5-eda)
6. [Data Preprocessing](#6-data-preprocessing)
7. [การพัฒนาโมเดล (Model Development)](#7-model-development)
   * [a. โมเดลที่ใช้ในการศึกษา](#7a-models)
   * [b. การประเมินประสิทธิภาพของโมเดล](#7b-evaluation)
8. [ผลการทดลอง (Results)](#8-results)
9. [สรุปผลการวิเคราะห์และข้อเสนอแนะ (Conclusion & Recommendations)](#9-conclusion)

---

<a id="1-introduction"></a>
## 1. บทนำ (Introduction)

ภาวะโรคอ้วน (Obesity) เป็นปัจจัยเสี่ยงสำคัญของโรคไม่ติดต่อเรื้อรัง (NCDs) เช่น โรคเบาหวานชนิดที่ 2 โรคหัวใจและหลอดเลือด และความดันโลหิตสูง จากการศึกษาปัจจัยเสี่ยงเชิงลึกพบว่า ประวัติคนในครอบครัวน้ำหนักเกิน การบริโภคอาหารแคลอรีสูง ช่วงวัย และระดับการออกกำลังกาย มีความสัมพันธ์กับภาวะโรคอ้วนอย่างมีนัยสำคัญทางสถิติ

โครงงานนี้จึงมุ่งพัฒนาโมเดล **Machine Learning (Binary Classification)** เพื่อทำนายความเสี่ยงการเกิดภาวะโรคอ้วน (`Obesity`: $\text{BMI} \ge 30$) จากพฤติกรรมการบริโภค การใช้ชีวิต และประวัติครอบครัว **โดยไม่ใช้ข้อมูลน้ำหนัก (`Weight`) และส่วนสูง (`Height`)** ในการคำนวณ เพื่อนำไปใช้คัดกรองกลุ่มเสี่ยงเบื้องต้นและวางแผนปรับเปลี่ยนพฤติกรรมสุขภาพได้อย่างตรงจุด

---

<a id="2-objectives"></a>
## 2. วัตถุประสงค์ (Objectives)

* เพื่อสร้างและเปรียบเทียบประสิทธิภาพของโมเดล Machine Learning ในการทำนายความเสี่ยงการเกิดภาวะโรคอ้วน ($\text{BMI} \ge 30$) จากข้อมูลประวัติครอบครัว พฤติกรรมการบริโภคอาหาร และการใช้ชีวิตประจำวัน โดยไม่ต้องอาศัยข้อมูลน้ำหนักและส่วนสูงโดยตรง
* เพื่อคัดเลือกแบบจำลองที่สามารถตรวจจับกลุ่มผู้ที่มีภาวะโรคอ้วนได้อย่างครอบคลุม (เน้นค่า **Recall** สูงเพื่อลดโอกาสคัดกรองกลุ่มเสี่ยงตกหล่น หรือ **False Negative**) สำหรับใช้เป็นเครื่องมือคัดกรองกลุ่มเสี่ยงเบื้องต้น

### คำถามวิจัยและสมมติฐาน (Research Questions & Hypotheses)
1. **H1:** ข้อมูลพฤติกรรมและประวัติครอบครัว (โดยไม่ใช้ `Weight` และ `Height`) สามารถทำนายภาวะโรคอ้วนได้ดีกว่าเกณฑ์พื้นฐาน (Baseline 53.86%) หรือไม่?
2. **H2:** ปัจจัยด้านพฤติกรรมใดที่เพิ่มความเสี่ยงภาวะโรคอ้วนมากที่สุด และปัจจัยใดที่ช่วยลดความเสี่ยง?
3. **H3:** การคงตัวแปร `Weight` และ `Height` ไว้ในโมเดลส่งผลให้เกิด **Target Leakage** จนความแม่นยำสูงเกินจริงมากน้อยเพียงใด?
4. **H4:** ระหว่าง **Logistic Regression** และ **Decision Tree** โมเดลใดเหมาะกับงานคัดกรองกลุ่มเสี่ยงเบื้องต้น (เน้น Recall สูงเพื่อลด False Negative) มากกว่ากัน?

---

<a id="3-data-source"></a>
## 3. แหล่งที่มาของข้อมูล (Data Source)

* **ชื่อชุดข้อมูล:** Estimation of Obesity Levels Based on Eating Habits and Physical Condition
* **แหล่งที่มา:** [UCI Machine Learning Repository (Dataset ID: 544)](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition) — Palechor & Manotas (2019)
* **ขนาดข้อมูล:** 2,111 แถว $\times$ 17 คอลัมน์ต้นฉบับ (16 Features + 1 Target) ไม่มีค่าสูญหาย (`Missing Values = 0`)
* **หมายเหตุสำคัญ:** ข้อมูลดั้งเดิมแบ่งระดับภาวะน้ำหนักออกเป็น 7 ระดับ (`NObeyesdad`) แต่ในโครงงานนี้แปลงเป็นปัญหา **Binary Classification (`Obesity`)** และตัดตัวแปรที่เป็น **Target Leakage** (`Weight`, `Height`, `BMI`) ออกในขั้นตอนการเทรนโมเดลจริง

---

<a id="4-data-dictionary"></a>
## 4. Data Dictionary

### ตัวแปรจากชุดข้อมูลต้นฉบับ (Original Variables: 17 ตัวแปร)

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
| 9 | `CAEC` | Categorical | ความถี่การรับประทานอาหารว่างระหว่างมื้อ | ฟีเจอร์เทรน (One-Hot Encoding) |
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

<a id="5-eda"></a>
## 5. การวิเคราะห์ข้อมูลเชิงสำรวจ (EDA)

จากการสำรวจชุดข้อมูลเบื้องต้นพบข้อสังเกตสำคัญดังนี้:

<img width="784" height="584" alt="image" src="https://github.com/user-attachments/assets/73489541-7cc4-488b-b382-0df9ef8edffb" />

* **การกระจายตัวของตัวแปรเป้าหมาย (`Obesity`):** มีความสมดุลใกล้เคียงกัน (Balanced Dataset) โดยกลุ่มไม่เป็นโรคอ้วน (`No`: $\text{BMI} < 30$) มี **1,137 ราย (53.86%)** และกลุ่มภาวะโรคอ้วน (`Yes`: $\text{BMI} \ge 30$) มี **974 ราย (46.14%)** ส่งผลให้เกณฑ์พื้นฐาน (**Baseline Accuracy**) อยู่ที่ **53.86%**

<img width="1384" height="919" alt="image" src="https://github.com/user-attachments/assets/fe11941b-82c9-4ace-a3ec-7175a3d6813c" />

* **ความสัมพันธ์ระหว่างปัจจัยพฤติกรรมกับภาวะโรคอ้วน (100% Stacked Bar Chart):** จากการวิเคราะห์สัดส่วนของตัวแปรกลุ่มหลัก ได้แก่ `family_history_with_overweight`, `FAVC`, `CAEC` และ `MTRANS` พบว่าผู้ที่มีประวัติคนในครอบครัวน้ำหนักเกินและผู้ที่บริโภคอาหารแคลอรีสูงเป็นประจำ มีสัดส่วนการเกิดภาวะโรคอ้วนสูงกว่ากลุ่มอื่นอย่างชัดเจน

---

<a id="6-data-preprocessing"></a>
## 6. Data Preprocessing

ขั้นตอนการเตรียมข้อมูลก่อนนำไปสร้างและประเมินโมเดลประกอบด้วย:
1. **Target Engineering:** ลบคอลัมน์ `NObeyesdad` เดิมออก คำนวณค่า $\text{BMI} = \frac{\text{Weight}}{\text{Height}^2}$ และสร้างตัวแปรเป้าหมาย `Obesity` (`Yes` / `1` เมื่อ $\text{BMI} \ge 30$ และ `No` / `0` เมื่อ $\text{BMI} < 30$)
2. **Data Type Conversion:** แปลงชนิดตัวแปรหมวดหมู่เป็น `category` และแปลงตัวแปรลำดับ/จำนวนนับ (`FCVC`, `NCP`, `CH2O`, `FAF`, `TUE`) เป็น `int`
3. **Categorical Encoding:** แปลงตัวแปรหมวดหมู่เป็นตัวเลขด้วย One-Hot Encoding (`pd.get_dummies(..., drop_first=True)`)
4. **Target Leakage Removal:** ตรวจสอบและตัดคอลัมน์ `Weight`, `Height` และ `BMI` ออกจากฟีเจอร์เทรนอย่างสมบูรณ์ เพื่อให้โมเดลเรียนรู้จากพฤติกรรมและประวัติครอบครัวเท่านั้น
5. **Safe Scaling Pipeline:** นำ `StandardScaler` เข้าไปไว้ภายใน `Pipeline` ของ `scikit-learn` สำหรับโมเดลเชิงเส้น เพื่อฟิตค่าสถิติเฉพาะบนชุด Train และป้องกัน **Scaling Leakage**

---

<a id="7-model-development"></a>
## 7. การพัฒนาโมเดล (Model Development)

<a id="7a-models"></a>
### 7.1 โมเดลที่ใช้ในการศึกษา
โครงงานนี้ศึกษาและเปรียบเทียบโมเดล 2 กลุ่มหลัก ได้แก่:
1. **Linear Models:**
   * **Logistic Regression:** ทดลองทั้งแบบไม่ปรับโทษ (`penalty=None`), **L2 Regularization** (ปรับค่า `C` ตั้งแต่ `0.01` ถึง `100.0`) และ **L1 Regularization / Lasso** (`solver='liblinear'`) พร้อมวางไว้ใน **Safe `Pipeline`** ร่วมกับ `StandardScaler` และกำหนด `max_iter=1000`
   * **Ridge Classifier:** ใช้เปรียบเทียบพฤติกรรม L2 Regularization (`alpha = 1/C`) และทดสอบผลกระทบของ Data Leakage
2. **Tree-Based Model:**
   * **Decision Tree Classifier (`criterion='gini'`):** ศึกษาโครงสร้างกฎการตัดสินใจผ่าน `export_text` และควบคุมปัญหา Overfitting ด้วยการปรับค่า `max_depth` และ `min_samples_leaf`

<a id="7b-evaluation"></a>
### 7.2 การประเมินประสิทธิภาพของโมเดล
* **การแบ่งชุดข้อมูลและ Cross-Validation:**
  * เปรียบเทียบ Hold-out Split แบบ **2-Way Stratified Split (70/30)** และ **3-Way Stratified Split (70/15/15)**
  * ประเมินความเสถียรของโมเดลด้วย **Stratified K-Fold Cross-Validation (`K=5` และ `K=10`)** โดยรายงานค่า **Mean $\pm$ SD** และ **Runtime**
  * ปรับจูน Hyperparameters ด้วย **`GridSearchCV`** (5-Fold Stratified CV, `scoring='f1'`) บนชุดแบ่ง **80/20** เพื่อวัดผลบน Unseen Test Set (20%)
* **เกณฑ์วัดประสิทธิภาพ (Evaluation Metrics):**
  * พิจารณา **Recall** ของกลุ่มภาวะโรคอ้วน (`Yes`) เป็นหลักควบคู่กับ **F1-Score**, **Precision**, **Accuracy**, **Confusion Matrix** และ **False Negative Rate** เทียบกับ Baseline (`53.86%`)

---

<a id="8-results"></a>
## 8. ผลการทดลอง (Results)

### 8.1 การทดลองเบื้องต้นและความเสถียรของพารามิเตอร์
* **Regularization & Complexity:** ในการทดสอบบนข้อมูลทั้งหมด การใช้ L2 Regularization ที่ `C=0.01` ลด Accuracy เหลือ `0.9048` (จาก `0.9730` เมื่อไม่ใช้ Regularization หรือ `penalty=None`) ส่วนในโมเดล Decision Tree การเพิ่ม `max_depth` ทำให้โมเดลจำข้อมูลฝึกมากขึ้น ขณะที่การเพิ่ม `min_samples_leaf` ช่วยลดความซับซ้อนของต้นไม้
* **Ridge vs Lasso & Multi-Seed Stability:** เมื่อแบ่ง Train/Test (70/30) โดยลบออกเฉพาะ `BMI` พบว่า **Lasso (`C=1.0`)** ได้ Test Accuracy ~98.90% สูงกว่า **Ridge (`C=1.0`)** (~97.32%) เล็กน้อยและช่วยคัดเลือกฟีเจอร์ในตัว นอกจากนี้ การทดสอบข้าม 5 Random Seeds (`42`, `100`, `2023`, `777`, `999`) พบว่าค่าพารามิเตอร์ที่ดีที่สุดเปลี่ยนไปตามการสุ่มแบ่งข้อมูล จึงจำเป็นต้องใช้ Cross-Validation ในขั้นตอนถัดไป

### 8.2 การตรวจสอบและแก้ไข Data Leakage
* **Target Leakage:** ก่อนตัด `Weight` และ `Height` ออก โมเดลให้ Test Accuracy สูงผิดปกติถึง **96.69% – 99.05%** แต่หลังตัดตัวแปรทั้งสองออกและประเมินบน Stratified 70/15/15 โมเดล Decision Tree (`max_depth=14`, `min_samples_leaf=10`) ให้ **Test Accuracy = 84.54%** (Gap ระหว่าง Train–Test = **6.25%**) ซึ่งสูงกว่า Baseline (`53.86%`) อย่างชัดเจนและสะท้อนความสามารถจริงจากข้อมูลพฤติกรรม
* **Scaling & Feature Selection Leakage:** ในชุดข้อมูลนี้ผลลัพธ์ระหว่างวิธี Contaminated กับ Safe `Pipeline` ออกมาเท่ากันทุกทศนิยม เนื่องจากฟีเจอร์หลักมีนัยสำคัญสูงและการทำ Stratified Split รักษาการกระจายตัวได้ดี อย่างไรก็ตาม การใช้ Safe `Pipeline` เป็นแนวทางที่ถูกต้องที่สุดเพื่อป้องกันข้อมูลรั่วไหลในสถานการณ์จริง

### 8.3 การประเมินแบบ Hold-out Split (2-Way Split vs 3-Way Split — No Leakage)
* **2-Way Stratified Split (Train 70% / Test 30%):** เปรียบเทียบ **Logistic Regression** (Safe `Pipeline`, `C=1.0`) กับ **Decision Tree** (`max_depth=5`, `min_samples_leaf=1`) บนชุดข้อมูลที่ตัด `Weight` และ `Height` ออกแล้ว เพื่อดูผล Classification Report และ Confusion Matrix เบื้องต้น
* **3-Way Stratified Split (Train 70% / Validation 15% / Test 15%):** แบ่งชุด Validation แยกออกมาต่างหากและเพิ่มการคุม Overfitting ของ Decision Tree (`max_depth=5`, `min_samples_leaf=5`) เพื่อประเมินผลบน Test Set (15%) ที่ไม่เคยถูกนำไปใช้ปรับแต่งมาก่อน
* **ข้อสังเกต:** เนื่องจากการประเมินแบบ Hold-out Split วัดผลเพียงการสุ่มแบ่งครั้งเดียว จึงนำไปสู่การประเมินความเสถียรด้วย **Stratified K-Fold Cross-Validation** ในขั้นตอนถัดไป

<img width="1784" height="716" alt="image" src="https://github.com/user-attachments/assets/8c1606c0-0069-4d03-8e5f-a2a1146bc3bc" />

### 8.4 ผล Stratified K-Fold Cross-Validation (`K=5` vs `K=10`)
*(พารามิเตอร์ตั้งต้น: Logistic Regression `C=1.0` ใน Safe `Pipeline` vs Decision Tree `max_depth=5`, `min_samples_leaf=5`)*

| Model | K-Folds | Accuracy (Mean $\pm$ SD) | Precision (Mean $\pm$ SD) | Recall (Mean $\pm$ SD) | F1-Score (Mean $\pm$ SD) | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | K = 5 | 78.87% $\pm$ 1.71% | 75.59% $\pm$ 2.84% | **80.36% $\pm$ 2.74%** | **77.84% $\pm$ 1.65%** | 0.0882s |
| **Decision Tree** | K = 5 | **79.68% $\pm$ 2.18%** | **81.94% $\pm$ 3.31%** | 72.18% $\pm$ 4.91% | 76.62% $\pm$ 2.86% | **0.0448s** |
| **Logistic Regression** | K = 10 | 78.68% $\pm$ 2.84% | 75.43% $\pm$ 3.80% | **80.17% $\pm$ 4.21%** | **77.63% $\pm$ 2.80%** | 0.1460s |
| **Decision Tree** | K = 10 | **79.73% $\pm$ 3.16%** | **81.89% $\pm$ 4.65%** | 72.37% $\pm$ 5.29% | 76.70% $\pm$ 3.80% | **0.0725s** |

<img width="984" height="584" alt="image" src="https://github.com/user-attachments/assets/29bd3439-8a83-40e7-84a8-ce920e2facb0" />

### 8.5 ผลการปรับจูน Hyperparameters ด้วย `GridSearchCV` (80/20 Split, No Leakage)

| Model | Best Parameters | Test Accuracy | Test Recall | Test F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **Logistic Regression (Tuned — Safe Pipeline)** | `{'lr__C': 0.01, 'lr__penalty': 'l2'}` | 77.07% | **91.79%** | 78.68% |
| **Decision Tree (Tuned)** | `{'max_depth': 12, 'min_samples_leaf': 1}` | **84.63%** | 83.08% | **83.29%** |

### 8.6 ปัจจัยที่มีอิทธิพลต่อความเสี่ยงการเกิดโรคอ้วน (Feature Importance)
* **ปัจจัยเพิ่มความเสี่ยงสูงสุด (Top Risk Drivers):**
  * **ประวัติครอบครัวน้ำหนักเกิน (`family_history_with_overweight_yes`):** อิทธิพลอันดับ 1 ในทั้งสองโมเดล (Decision Tree Importance **19.22%**, Logistic Regression Coef **+0.67**)
  * **อายุ (`Age`):** อิทธิพลอันดับ 2 (Decision Tree Importance **15.56%**, Logistic Regression Coef **+0.35**)
  * **บริโภคอาหารแคลอรีสูงเป็นประจำ (`FAVC_yes`):** Logistic Regression Coef **+0.39**
  * **รับประทานอาหารว่างระหว่างมื้อบางครั้ง (`CAEC_Sometimes`):** Decision Tree Importance **9.36%**, Logistic Regression Coef **+0.36**
* **ปัจจัยช่วยลดความเสี่ยง / เกราะป้องกัน (Protective Factors — สัมประสิทธิ์เชิงลบใน Logistic Regression):**
  * **การติดตามและควบคุมแคลอรีต่อวัน (`SCC_yes`):** Coef **-0.24**
  * **ความถี่การออกกำลังกายสม่ำเสมอ (`FAF`):** Coef **-0.16**
  * **การเดินทางด้วยการเดินเท้า (`MTRANS_Walking`):** Coef **-0.13**

---

<a id="9-conclusion"></a>
## 9. สรุปผลการวิเคราะห์และข้อเสนอแนะ (Conclusion & Recommendations)

### สรุปผลการเลือกโมเดล
* **งานคัดกรองกลุ่มเสี่ยงด่านแรก (Health Screening):** เลือก **Logistic Regression (Safe Pipeline)** เป็นโมเดลหลัก เนื่องจากให้ **Recall สูงกว่าทั้งก่อนจูน** (`80.17%` $\pm$ `4.21%` ที่ `K=10` พร้อม SD ต่ำกว่าทุกเกณฑ์) **และหลังจูนด้วย GridSearchCV** (Test Recall พุ่งสูงถึง **91.79%**) ช่วยลดโอกาสคัดกรองผู้มีภาวะโรคอ้วนตกหล่น (**False Negative**) ได้ดีที่สุด
* **งานที่ต้องการความสมดุลและการตีความกฎ:** เลือก **Decision Tree (Tuned)** เป็นโมเดลทางเลือก เนื่องจากหลังจูนด้วย `GridSearchCV` สามารถทำ **Test F1-Score ได้สูงกว่าที่ 83.29%** (Test Accuracy **84.63%**) และอธิบายเงื่อนไขการตัดสินใจได้ง่าย

### Key Takeaways
1. **Most Surprising Result:** การตัดตัวแปร Target Leakage (`Weight`, `Height`, `BMI`) ทำให้ Test Accuracy ลดจากเกือบ `100%` ลงมาสู่ระดับที่ใช้งานได้จริง (`84.54%`) และหลังทำ `GridSearchCV` พบ Trade-off ชัดเจนระหว่าง **Logistic Regression (Tuned)** ที่เด่นด้าน **Test Recall (91.79%)** กับ **Decision Tree (Tuned)** ที่เด่นด้าน **Test F1-Score (83.29%)**
2. **One Thing Now Done Differently:** เปลี่ยนจากการดูเพียง Accuracy รวม มาพิจารณา **Recall** คู่กับ **F1-Score** และ **Baseline**, วาง Safe `Pipeline` (`StandardScaler` + `max_iter=1000`), ตัด Target Leakage ตั้งแต่ต้น และใช้ `GridSearchCV` ภายใน Stratified K-Fold CV
3. **Trust in Final Test Score:** ผลช่วงที่ยังไม่ได้ตัด `Weight` และ `Height` เชื่อถือได้ต่ำเนื่องจากเกิด Target Leakage ส่วนผลหลังตัดตัวแปรดังกล่าวออกและใช้ Safe `Pipeline` เชื่อถือได้ในระดับสูง

### ข้อจำกัดและข้อเสนอแนะสำหรับงานในอนาคต (Limitations & Future Work)
* **ปิด Preprocessing Leakage ให้สมบูรณ์:** ย้ายขั้นตอน One-Hot Encoding (`pd.get_dummies`) เข้าไปอยู่ใน `ColumnTransformer` ภายใน `Pipeline` เพื่อป้องกันการรั่วไหลของโครงสร้างหมวดหมู่ก่อนแบ่ง Train/Test
* **Nested Cross-Validation:** ยกระดับจาก `GridSearchCV` บน 80/20 Split เดียว ไปใช้ **Nested Cross-Validation** เพื่อลดความแปรปรวนของการเลือกพารามิเตอร์
* **Decision Threshold Tuning:** ปรับจุดตัดความน่าจะเป็น (Threshold) ให้เหมาะกับนโยบายคัดกรองทางการแพทย์ เพื่อคุมสมดุลระหว่าง Precision และ Recall
* **Ensemble Models:** ทดลองโมเดลกลุ่ม Ensemble เช่น Random Forest หรือ Gradient Boosting ควบคู่กับการเก็บข้อมูลพฤติกรรมสุขภาพเพิ่มเติม

---

### เครื่องมือและวิธีรันโค้ด (Tech Stack & How to Run)
* **ภาษาและไลบรารีหลัก:** Python 3, `ucimlrepo`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

```bash
pip install ucimlrepo pandas numpy scikit-learn matplotlib seaborn
```
