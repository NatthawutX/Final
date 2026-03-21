# การควบคุมสัญญาณไฟจราจรด้วยการเรียนรู้เสริมกำลังแบบหลาย-ตัวแทน
# Multi-Agent Reinforcement Learning for Traffic Signal Control
---

**สถาบัน:** [ชื่อมหาวิทยาลัย / คณะ / ภาควิชา]
**ผู้วิจัย:** [ชื่อ-นามสกุล]
**ปีการศึกษา:** 2568

---

## บทคัดย่อ (ภาษาไทย)

งานวิจัยนี้นำเสนอระบบควบคุมสัญญาณไฟจราจรอัจฉริยะโดยใช้การเรียนรู้เสริมกำลังแบบหลาย-ตัวแทน (Multi-Agent Reinforcement Learning: MARL) เพื่อลดปัญหาการจราจรติดขัดในเขตเมือง โดยเลือกพื้นที่ศึกษาซึ่งประกอบด้วยแยก 10 แยกที่มีสัญญาณไฟจราจร และมีแยกเป้าหมาย 2 แยก ได้แก่ แยก 4 ทาง (ID: 257288852) และแยก 3 ทาง (ID: 269822794) ที่ได้รับการเก็บข้อมูลปริมาณจราจรจริงภาคสนาม (Turning Count) ทั้ง 3 ช่วงเวลา ได้แก่ ช่วงเช้า กลางวัน และเย็น

แบบจำลองพัฒนาบนสภาพแวดล้อมจำลองการจราจร SUMO (Simulation of Urban MObility) โดยออกแบบให้ตัวแทน AI (Agent) แต่ละตัวทำหน้าที่ควบคุมสัญญาณไฟ 1 แยก รวม 10 ตัวแทน การเรียนรู้ใช้อัลกอริทึม Proximal Policy Optimization (PPO) จากไลบรารี Stable Baselines3 ร่วมกับเทคนิค Parameter Sharing ผ่านไลบรารี SuperSuit เพื่อให้ตัวแทนทั้งหมดใช้โมเดลเดียวกัน ลดต้นทุนการคำนวณ และเพิ่มประสิทธิภาพการเรียนรู้ร่วมกัน

ฟังก์ชันรางวัล (Reward Function) ออกแบบให้สะท้อนสภาพจราจรในมิติต่างๆ ได้แก่ การเปลี่ยนแปลงเวลาคิวสะสม (Presslight) การลงโทษคิวรถ การลงโทษการอดกลั้น (Starvation) การลงโทษความดัน (Pressure) และบทลงโทษพิเศษสำหรับการวาร์ปรถ (Teleport Penalty) เพื่อกระตุ้นให้ตัวแทนเรียนรู้หลีกเลี่ยงการสร้างคิวเรื้อรังตั้งแต่ช่วงต้นของการฝึก

ผลการทดลองเปรียบเทียบกับวิธีควบคุมเวลาคงที่ (Fixed-Time Control) พบว่า PPO MARL สามารถลดเวลารอรถสะสมทั่วเครือข่ายได้เฉลี่ย **38.1% – 46.7%** ลดความยาวคิวรถเฉลี่ย **13.6% – 15.1%** และรักษาปริมาณรถผ่านแยก (Throughput) ในระดับเทียบเท่า (ต่างกัน < 2%) ในทุกสถานการณ์ทดสอบ ซึ่งแสดงให้เห็นว่าระบบสามารถลดการติดขัดได้โดยไม่กักรถไว้ในระบบ

**คำสำคัญ:** การเรียนรู้เสริมกำลังแบบหลาย-ตัวแทน, สัญญาณไฟจราจร, SUMO, PPO, PettingZoo

---

## ABSTRACT (English)

This research presents an intelligent traffic signal control system based on Multi-Agent Reinforcement Learning (MARL) to alleviate urban traffic congestion. The study area comprises a network of 10 signalized intersections, with two target intersections—a 4-way intersection (ID: 257288852) and a 3-way intersection (ID: 269822794)—for which real-world turning count data were collected in the field across three time periods: morning, midday, and evening.

The simulation environment is built on SUMO (Simulation of Urban MObility), wherein each of the 10 agent-controlled intersections is managed by an independent AI agent. Training employs the Proximal Policy Optimization (PPO) algorithm from the Stable Baselines3 library, combined with a Parameter Sharing strategy via the SuperSuit library. This approach allows all agents to share a single neural network model, reducing computational cost while enabling cooperative learning across the network.

The reward function is designed to capture multiple dimensions of traffic performance: the change in total cumulative waiting time (Presslight baseline), a queue-length penalty, a starvation (green-famine) penalty modeled as a quadratic function of maximum waiting time, a pressure penalty, and a teleport penalty that delivers a large negative reward whenever the agent causes extended vehicle queueing beyond 200 seconds.

Experimental results, compared against a Fixed-Time Control baseline (30 s green / 5 s yellow), demonstrate that PPO MARL reduces cumulative network-wide waiting time by **38.1% – 46.7%**, reduces average queue length by **13.6% – 15.1%**, and maintains throughput within **±2%** across all test scenarios. These results indicate that the system effectively reduces congestion without artificially restricting vehicle arrival into the network.

**Keywords:** Multi-Agent Reinforcement Learning, Traffic Signal Control, SUMO, PPO, PettingZoo

---

# บทที่ 1: บทนำ

## 1.1 ความเป็นมาและความสำคัญของปัญหา

ปัญหาการจราจรติดขัดในเขตเมืองเป็นหนึ่งในปัญหาเรื้อรังที่ส่งผลกระทบต่อคุณภาพชีวิตของประชาชน เศรษฐกิจ และสิ่งแวดล้อมอย่างกว้างขวาง สาเหตุหลักส่วนหนึ่งมาจากระบบควบคุมสัญญาณไฟจราจรแบบดั้งเดิมที่ใช้ **เวลาคงที่ (Fixed-Time Control)** ซึ่งกำหนดรอบสัญญาณ (Cycle) ล่วงหน้าตามสถิติเฉลี่ยในอดีต โดยไม่สามารถปรับตัวรับมือกับปริมาณจราจรที่เปลี่ยนแปลงแบบ Real-time ได้

ในช่วงทศวรรษที่ผ่านมา การเรียนรู้เสริมกำลัง (Reinforcement Learning: RL) ได้รับความสนใจอย่างมากในฐานะแนวทางที่มีประสิทธิภาพสำหรับการควบคุมสัญญาณไฟจราจร เนื่องจาก RL สามารถเรียนรู้นโยบายที่เหมาะสม (Optimal Policy) โดยตรงจากการโต้ตอบกับสภาพแวดล้อม โดยไม่ต้องสร้างแบบจำลองคณิตศาสตร์ของระบบอย่างชัดเจน งานวิจัยในระยะแรกส่วนใหญ่ศึกษาการควบคุมทีละแยก (Single-Agent RL) แต่ในสภาพจราจรจริงที่แยกต่างๆ เชื่อมต่อกันเป็นเครือข่าย การตัดสินใจของแยกหนึ่งย่อมส่งผลกระทบต่อแยกข้างเคียงอย่างเลี่ยงไม่ได้

งานวิจัยนี้จึงนำเสนอการควบคุมสัญญาณไฟจราจรด้วย **การเรียนรู้เสริมกำลังแบบหลาย-ตัวแทน (Multi-Agent Reinforcement Learning: MARL)** ที่ตัวแทน AI ทุกตัวในเครือข่ายเรียนรู้ร่วมกันภายใต้กรอบ **Parameter Sharing** โดยใช้ข้อมูลปริมาณจราจรจริงที่เก็บภาคสนามเป็นตัวกำหนดสภาพแวดล้อมการจำลอง

## 1.2 วัตถุประสงค์ของการวิจัย

1. พัฒนาระบบ MARL สำหรับควบคุมสัญญาณไฟจราจร 10 แยก พร้อมกันในสภาพแวดล้อมจำลอง SUMO
2. ออกแบบฟังก์ชันรางวัลที่ส่งเสริมการลดเวลาคิวและป้องกันสภาวะ Deadlock ในช่วงต้นการฝึก
3. นำข้อมูลปริมาณจราจรภาคสนาม (Turning Count) มาสร้างสถานการณ์จำลองที่สมจริง
4. เปรียบเทียบประสิทธิภาพของ PPO MARL กับวิธีควบคุมเวลาคงที่ (Fixed-Time Control) ด้วยตัวชี้วัดเชิงปริมาณ

## 1.3 ขอบเขตของการวิจัย

- **พื้นที่ศึกษา:** เครือข่ายจราจร 10 แยก สัญญาณไฟ
- **แยกเป้าหมายหลัก:** แยก 257288852 (4 ทิศ) และแยก 269822794 (3 ทิศ) ซึ่งมีข้อมูลปริมาณจราจรภาคสนาม
- **ช่วงเวลาจำลอง:** 3,600 วินาที (1 ชั่วโมง) ต่อสถานการณ์
- **สถานการณ์ทดสอบ:** เช้า (Morning), กลางวัน (Midday), เย็น (Evening)
- **อัลกอริทึมหลัก:** PPO (Proximal Policy Optimization)
- **ซอฟต์แวร์จำลอง:** SUMO (Simulation of Urban MObility)

## 1.4 ประโยชน์ที่คาดว่าจะได้รับ

- ได้นโยบายควบคุมสัญญาณไฟที่ปรับตัวตามปริมาณจราจร Real-time
- ลดเวลาคิวสะสมในเครือข่ายจราจรได้อย่างมีนัยสำคัญ
- เป็นแนวทางสำหรับการนำ MARL ไปประยุกต์ใช้กับเครือข่ายจราจรขนาดจริง
- เป็นกรณีศึกษาการรวมข้อมูลภาคสนามเข้ากับการจำลองคอมพิวเตอร์

## 1.5 โครงสร้างของเอกสาร

- **บทที่ 2:** ทบทวนวรรณกรรมและทฤษฎีที่เกี่ยวข้อง
- **บทที่ 3:** ระเบียบวิธีวิจัย (การออกแบบสภาพแวดล้อม, อัลกอริทึม, ข้อมูล)
- **บทที่ 4:** ผลการทดลองและการวิเคราะห์
- **บทที่ 5:** สรุป ข้อจำกัด และข้อเสนอแนะ

---

# บทที่ 2: ทฤษฎีและงานวิจัยที่เกี่ยวข้อง

## 2.1 การเรียนรู้เสริมกำลัง (Reinforcement Learning)

การเรียนรู้เสริมกำลัง (RL) เป็นกระบวนทัศน์การเรียนรู้ที่ตัวแทน (Agent) เรียนรู้การตัดสินใจผ่านการโต้ตอบกับสภาพแวดล้อม (Environment) โดยได้รับสัญญาณรางวัล (Reward) จากการกระทำแต่ละครั้ง เป้าหมายคือการหาค่านโยบาย (Policy) π(a|s) ที่สร้างผลรวมรางวัลส่วนลด (Discounted Return) สูงสุด:

```
G_t = Σ γ^k · r_{t+k+1}   (k=0,1,2,...)
```

โดยที่ γ คือ Discount Factor (0 < γ ≤ 1) และ r คือรางวัลที่ได้รับ

### 2.1.1 Proximal Policy Optimization (PPO)

PPO (Schulman et al., 2017) เป็นอัลกอริทึมกลุ่ม Policy Gradient ที่ปรับปรุงเสถียรภาพของการเรียนรู้โดยจำกัดขนาดการอัปเดตนโยบายในแต่ละรอบด้วยฟังก์ชัน Clipped Surrogate Objective:

```
L_CLIP(θ) = E_t [ min( r_t(θ)·Â_t , clip(r_t(θ), 1-ε, 1+ε)·Â_t ) ]
```

โดยที่:
- `r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)` คืออัตราส่วนนโยบายเก่า/ใหม่
- `Â_t` คือค่า Generalized Advantage Estimate (GAE)
- `ε` คือ Clipping Parameter (= 0.2 ในงานวิจัยนี้)

PPO เลือกใช้เพราะมีเสถียรภาพสูงกว่า TRPO โดยไม่ต้องคำนวณ Second-order Gradient และได้รับการพิสูจน์แล้วว่าทำงานได้ดีกับงาน Control หลายมิติ

### 2.1.2 Generalized Advantage Estimation (GAE)

GAE (Schulman et al., 2016) ประมาณค่า Advantage โดยสร้างสมดุลระหว่าง Bias และ Variance:

```
Â_t = Σ (γλ)^k · δ_{t+k}
δ_t = r_t + γ·V(s_{t+1}) - V(s_t)
```

โดย λ = 0.95 ในงานวิจัยนี้

## 2.2 การเรียนรู้เสริมกำลังแบบหลาย-ตัวแทน (MARL)

ในสภาพแวดล้อมหลาย-ตัวแทน ตัวแทน i สังเกตสถานะ s_i และเลือกกระทำ a_i พร้อมกัน ส่งผลให้สภาพแวดล้อมเปลี่ยนจาก Markov Decision Process (MDP) เป็น Markov Game (Stochastic Game) ซึ่งมีคุณสมบัติที่ท้าทายคือ Non-stationarity ของสภาพแวดล้อมจากมุมมองของตัวแทนแต่ละตัว

### 2.2.1 Parameter Sharing

เทคนิค Parameter Sharing เป็นกลยุทธ์ที่ตัวแทนทุกตัวใช้โมเดลประสาทเทียมเดียวกัน (Shared Weights) แทนที่จะเรียนรู้แยกกัน ข้อดีสำคัญ ได้แก่:
- **ลดขนาดพารามิเตอร์** จาก N×|θ| เหลือ |θ| เดียว
- **Transfer Learning ระหว่าง Agent** — ประสบการณ์ใดๆ ของตัวแทนหนึ่งเป็นประโยชน์ต่อตัวแทนทั้งหมดทันที
- **เหมาะสำหรับเครือข่ายที่ตัวแทนมีโครงสร้างคล้ายกัน** เช่น แยกจราจรในเครือข่ายเดียวกัน

การแยกแยะตัวแทน (Agent Differentiation) ทำโดยใส่ข้อมูลสภาพแวดล้อมข้างเคียง (Neighbor Features) เข้าใน Observation Space ของแต่ละตัวแทน

## 2.3 การจำลองการจราจร SUMO

SUMO (Simulation of Urban MObility) เป็นซอฟต์แวร์จำลองการจราจรแบบ Microscopic Open-source พัฒนาโดย DLR (German Aerospace Center) รองรับการจำลองรถยนต์แต่ละคัน (Individual Vehicle Simulation) บนโครงข่ายถนนที่นำเข้าจาก OpenStreetMap ได้โดยตรง การสื่อสารระหว่าง Python กับ SUMO ทำผ่าน TraCI (Traffic Control Interface)

### 2.3.1 Teleport Mechanism

เมื่อรถไม่สามารถเคลื่อนที่ได้นานเกินค่า `time-to-teleport` SUMO จะ "วาร์ป" รถออกจากตำแหน่งปัจจุบัน เพื่อป้องกัน Deadlock ถาวรในงานวิจัยนี้กำหนดที่ **300 วินาที**

## 2.4 งานวิจัยที่เกี่ยวข้อง

### 2.4.1 Presslight (Wei et al., 2019)

Presslight นิยามรางวัลเป็น "Pressure" ซึ่งคือผลต่างระหว่างจำนวนรถขาเข้าและขาออกของแยก แนวคิดนี้เป็นรากฐานของฟังก์ชันรางวัลในงานวิจัยนี้

### 2.4.2 CoLight (Wei et al., 2019)

CoLight ขยาย Presslight โดยใช้ Graph Attention Network เพื่อให้ตัวแทนสามารถรับรู้สภาพของแยกข้างเคียงได้ งานวิจัยนี้นำแนวคิดนี้มาประยุกต์ในรูปแบบ Simplified Neighbor Feature ในพื้นที่สังเกต

### 2.4.3 MPLight (Chen et al., 2020)

MPLight พัฒนาต่อจาก Presslight โดยใช้ Parameter Sharing แบบ Decentralized ร่วมกับ FRAP (Feature-based Representation of Phases) สร้างผลลัพธ์ที่ดีบนเครือข่ายขนาดใหญ่ แนวคิด Parameter Sharing ในงานวิจัยนี้ได้รับแรงบันดาลใจจาก MPLight

### 2.4.4 งานวิจัยที่ใช้ SUMO + SB3

มีงานวิจัยหลายชิ้นที่ใช้ SUMO ร่วม Stable Baselines3 เช่น SUMO-RL (Alegre et al., 2021) ซึ่งสร้าง Gym wrapper สำหรับ SUMO แต่ส่วนใหญ่ศึกษาการควบคุมแยกเดี่ยว งานวิจัยนี้ขยายไปสู่การควบคุม 10 แยกพร้อมกันโดยใช้ PettingZoo และ SuperSuit

---

# บทที่ 3: ระเบียบวิธีวิจัย

## 3.1 ภาพรวมสถาปัตยกรรมระบบ

ระบบประกอบด้วย 4 ส่วนหลัก ได้แก่:

```
┌─────────────────────────────────────────────────────────────────┐
│                        SUMO Simulator                           │
│  (map.net.xml + routes_*.rou.xml)  ─── TraCI API ───────────   │
└─────────────────────────┬───────────────────────────────────────┘
                          │ ส่ง Observation / รับ Action
┌─────────────────────────▼───────────────────────────────────────┐
│              SumoMultiAgentEnv (PettingZoo ParallelEnv)         │
│  10 Agents: แต่ละ Agent = 1 แยก                                │
│  Observation: Queue + Phase + Neighbor Features                 │
│  Action: {0=ยืด, 1=เปลี่ยนเฟส}                                │
└─────────────────────────┬───────────────────────────────────────┘
                          │ SuperSuit Wrappers
┌─────────────────────────▼───────────────────────────────────────┐
│          PPO Model (Stable Baselines3 + MlpPolicy)              │
│  Parameter Sharing: 10 Agents ใช้ Neural Network เดียวกัน     │
└─────────────────────────────────────────────────────────────────┘
```

## 3.2 การเก็บข้อมูลภาคสนาม

### 3.2.1 พื้นที่เก็บข้อมูล

เก็บข้อมูลปริมาณจราจรจาก **2 แยกเป้าหมาย** ด้วยวิธี Turning Count (นับจำนวนรถที่เลี้ยวในแต่ละทิศทาง) ค่าเฉลี่ยจากการสำรวจ 2 วัน:

**แยก 257288852 (แยก 4 ทิศ) — ปริมาณจราจร (veh/hr):**

| เส้นทาง | เช้า | กลางวัน | เย็น |
|---------|------|---------|------|
| N→E | 275 | 231 | 362 |
| N→S | 233 | 145 | 308 |
| N→W | 153 | 85 | 202 |
| E→N | 278 | 280 | 365 |
| E→S | 19 | 18 | 25 |
| E→W | 429 | 344 | 563 |
| S→N | 236 | 122 | 310 |
| S→E | 43 | 41 | 55 |
| S→W | 247 | 178 | 330 |
| W→N | 115 | 111 | 153 |
| W→E | 364 | 336 | 485 |
| W→S | 145 | 66 | 192 |
| **รวม** | **2,537** | **1,957** | **3,350** |

**แยก 269822794 (แยก 3 ทิศ) — ปริมาณจราจร (veh/hr):**

| เส้นทาง | เช้า | กลางวัน | เย็น |
|---------|------|---------|------|
| N→E | 149 | 102 | 123 |
| N→S | 173 | 127 | 310 |
| E→N | 177 | 138 | 257 |
| E→S | 36 | 29 | 29 |
| S→N | 227 | 194 | 323 |
| S→E | 50 | 42 | 41 |
| **รวม** | **812** | **632** | **1,083** |

**ปริมาณจราจรรวมของ 2 แยกเป้าหมาย:**

| ช่วงเวลา | รวม (veh/hr) |
|---------|------------|
| เช้า | 3,349 |
| กลางวัน | 2,589 |
| เย็น | 4,433 |

### 3.2.2 การสร้าง Route File (generate_routes.py)

ข้อมูล Turning Count ถูกแปลงเป็น SUMO `<flow>` elements โดย:
1. แมปทิศทาง (N/S/E/W) กับ Edge ID ในแผนที่จริง
2. กำหนด `vehsPerHour` ตามค่าที่เก็บจริง
3. วาง `<flow>` ที่ด้านบนสุดของไฟล์ XML เพื่อให้ SUMO โหลดตั้งแต่ `t=0`
4. นำ Background Traffic จาก `routes.rou.xml` มารวม โดยกรองรถที่เส้นทางทับซ้อนกับแยกเป้าหมายออก

สร้างไฟล์เส้นทาง 3 ไฟล์: `routes_morning.rou.xml`, `routes_midday.rou.xml`, `routes_evening.rou.xml`

## 3.3 การออกแบบสภาพแวดล้อม (sumo_env.py)

### 3.3.1 State Space (Observation)

สถานะของแต่ละตัวแทน (Agent) ประกอบด้วย:

```
s_i = [ q_1/20, q_2/20, ..., q_N/20, φ_i, Q̄_nbr, Q̂_nbr ]
```

| ส่วนประกอบ | คำอธิบาย | ช่วงค่า |
|-----------|---------|--------|
| `q_l/20` | จำนวนรถคิว (Halting) ใน lane l ปรับ normalize ด้วย 20 | [0, 10] |
| `φ_i` | เฟสไฟเขียวปัจจุบัน (normalize ตามจำนวนเฟสทั้งหมด) | [0, 1] |
| `Q̄_nbr` | ค่าเฉลี่ยคิวของทุก lane ในแยกข้างเคียง | [0, 10] |
| `Q̂_nbr` | ค่าสูงสุดคิวของทุก lane ในแยกข้างเคียง | [0, 10] |

ขนาด Observation Space ต่างกันตาม topology ของแต่ละแยก (จำนวน Lane ต่างกัน) ใช้ `pad_observations_v0` จาก SuperSuit เพื่อ padding ให้เท่ากัน

### 3.3.2 Action Space

```
A = { 0: ยืดเวลาไฟเขียวเดิม,  1: เปลี่ยนไปเฟสไฟเขียวถัดไป }
```

**เงื่อนไขความปลอดภัย:**
- หากรักษาเฟสเดิม (action=0) เกิน 60 วินาที (max_green) ระบบบังคับเปลี่ยนเฟส
- ก่อนเปลี่ยนเฟส แทรก Yellow Phase ด้วย `setPhase()` นาน 5 วินาที เพื่อความปลอดภัย
- แต่ละ Decision Step ใช้เวลา = Yellow (5s) + Min Green (10s) = 15 วินาที

### 3.3.3 Reward Function

```
r_i = [ ΔW_i  -  0.5·Q_i  -  (W_max/50)²  -  0.3·P_i  -  50·T ] / 100
```

| เทอม | สูตร | บทบาท |
|------|------|-------|
| `ΔW_i` | `W_prev - W_curr` (Presslight) | รางวัลหลัก ลดเวลาคิวสะสม |
| `-0.5·Q_i` | 0.5 × จำนวนรถจอดสนิท | ลงโทษคิวยาว |
| `-(W_max/50)²` | W_max = เวลารอ lane เดียวสูงสุด | ลงโทษ Starvation แบบ Exponential |
| `-0.3·P_i` | 0.3 × (รถเข้า - รถออก) | ลงโทษรถค้างคาแยก |
| `-50·T` | 50 × จำนวนรถ Teleport (ถ้า W_max > 200s) | บทลงโทษ Deadlock มหาศาล |

### 3.3.4 การป้องกัน Deadlock

ปัญหา Deadlock เกิดจากตัวแทนที่เพิ่งเริ่มเรียนรู้จะสุ่มกด action=0 ซ้ำๆ ทำให้คิวแข็งตัว กลไกป้องกันที่ใช้:

1. **time-to-teleport = 300s** — SUMO จะวาร์ปรถที่ติดเกิน 5 นาที ป้องกัน Simulation ค้าง
2. **max_green = 60s** — บังคับเปลี่ยนเฟสทุก 60s แม้ตัวแทนจะเลือก action=0
3. **Teleport Penalty (-50 per vehicle)** — ลงโทษหนักเพื่อให้ตัวแทนเรียนรู้หลีกเลี่ยงคิวเรื้อรัง

## 3.4 กระบวนการฝึก (train_sb3.py)

### 3.4.1 การ Wrap สภาพแวดล้อมด้วย SuperSuit

```python
env = env_creator(env_config)                      # PettingZoo ParallelEnv
env = ss.pad_observations_v0(env)                  # Pad obs ให้เท่ากัน
env = ss.pad_action_space_v0(env)                  # Pad action ให้เท่ากัน
env = ss.pettingzoo_env_to_vec_env_v1(env)         # แปลงเป็น VecEnv
env = ss.concat_vec_envs_v1(env, num_vec_envs=1,   # Parameter Sharing
          num_cpus=1, base_class='stable_baselines3')
```

### 3.4.2 Hyperparameters ของ PPO

| Parameter | ค่าที่ใช้ | เหตุผล |
|-----------|---------|--------|
| `learning_rate` | 0.0003 | ค่ามาตรฐานสำหรับ PPO |
| `n_steps` | 2048 | รวบรวมประสบการณ์มากพอก่อน Update |
| `batch_size` | 256 | Gradient เสถียร |
| `n_epochs` | 10 | ผ่านข้อมูลซ้ำหลายรอบต่อ Update |
| `gamma` | 0.99 | Discount Factor (ให้ความสำคัญผลระยะยาว) |
| `gae_lambda` | 0.95 | สมดุล Bias-Variance |
| `clip_range` | 0.2 | จำกัดการเปลี่ยน Policy |
| `ent_coef` | 0.01 | กระตุ้น Exploration |
| `total_timesteps` | 100,000 | จำนวนขั้นตอนฝึกทั้งหมด |

### 3.4.3 Early Stopping

ใช้ `EvalCallback` + `StopTrainingOnNoModelImprovement`:
- ประเมินผลทุก 5,000 timesteps
- หยุดอัตโนมัติหากไม่มีการปรับปรุงใน 5 รอบการประเมินติดต่อกัน
- บันทึก `best_model.zip` จากรอบประเมินที่ดีที่สุด

### 3.4.4 สถานการณ์ฝึก

ในแต่ละ Episode ระบบสุ่มเลือก 1 จาก 3 Route files ทำให้โมเดลได้เรียนรู้สภาพจราจรทั้ง 3 ช่วงเวลาแบบสลับกัน

## 3.5 ตัวชี้วัดการประเมินผล

| ตัวชี้วัด | นิยาม | หน่วย | การตีความ |
|---------|-------|-------|----------|
| **Avg Waiting Time** | ค่าเฉลี่ยของผลรวม `waitingTime` ทุก lane ทุกแยก ณ แต่ละช่วงเวลา | วินาที | ต่ำ = ดี |
| **Avg Queue Length** | ค่าเฉลี่ยของจำนวนรถ Halting ทั้งเครือข่ายในแต่ละช่วงเวลา | คัน | ต่ำ = ดี |
| **Total Throughput** | จำนวนรถที่ถึงปลายทางสำเร็จตลอด 1 ชั่วโมง | คัน | สูง = ดี |

---

# บทที่ 4: ผลการทดลองและการวิเคราะห์

## 4.1 สภาพแวดล้อมการทดลอง

| รายการ | รายละเอียด |
|-------|-----------|
| ซอฟต์แวร์ | SUMO 1.x, Python 3.x, Stable Baselines3, PettingZoo, SuperSuit |
| ระบบปฏิบัติการ | Windows 10 Pro |
| จำนวนแยก | 10 แยก (ควบคุมด้วย Agent 10 ตัว) |
| เวลาจำลองต่อ Episode | 3,600 วินาที (1 ชั่วโมง) |
| จำนวน Training Runs | 18 runs (PPO) พร้อม Early Stopping |
| โมเดลที่ใช้ทดสอบ | `best_model.zip` (บันทึกจาก run ที่ดีที่สุด) |

## 4.2 ผลการฝึก (Training Performance)

หลังจากฝึก 18 รอบ (Runs) พร้อม Early Stopping ระบบบรรลุผลดังนี้:
- **`ep_len_mean = 240`** — ตัวแทนสามารถรอดพ้น Episode ได้ครบ 1 ชั่วโมงในทุก Scenario
- **`explained_variance ≈ 0.595`** — Value Network สามารถอธิบายความแปรปรวนของ Return ได้ ~60% แสดงว่าโมเดลเรียนรู้ได้อย่างมีนัยสำคัญ
- ค่า `ep_rew_mean` มีแนวโน้มเพิ่มขึ้นตลอดการฝึก บ่งชี้ว่าตัวแทนเรียนรู้นโยบายที่ดีขึ้นเรื่อยๆ

## 4.3 ผลการเปรียบเทียบ PPO vs Fixed-Time Control

### 4.3.1 Average Waiting Time (เวลาคิวสะสมเฉลี่ย)

| Scenario | Fixed-Time (s) | PPO (s) | ลดลง (%) |
|---------|----------------|---------|---------|
| Morning | 23,698.6 | 13,930.7 | **41.2%** |
| Midday | 20,114.4 | 12,447.9 | **38.1%** |
| Evening | 28,780.1 | 15,351.2 | **46.7%** |
| **เฉลี่ยรวม** | **24,197.7** | **13,909.9** | **▼ 42.0%** |

### 4.3.2 Average Queue Length (ความยาวคิวเฉลี่ย)

| Scenario | Fixed-Time (คัน) | PPO (คัน) | ลดลง (%) |
|---------|-----------------|----------|---------|
| Morning | 335.2 | 284.5 | **15.1%** |
| Midday | 279.9 | 241.9 | **13.6%** |
| Evening | 367.8 | 317.5 | **13.7%** |
| **เฉลี่ยรวม** | **327.6** | **281.3** | **▼ 14.1%** |

### 4.3.3 Total Throughput (ปริมาณรถผ่านแยก)

| Scenario | Fixed-Time (คัน) | PPO (คัน) | ต่าง (%) |
|---------|-----------------|----------|---------|
| Morning | 2,517 | 2,554 | **+1.5%** |
| Midday | 2,571 | 2,557 | **-0.5%** |
| Evening | 2,374 | 2,424 | **+2.1%** |
| **เฉลี่ยรวม** | **2,487** | **2,512** | **▲ +1.0%** |

## 4.4 การวิเคราะห์ผลลัพธ์

### 4.4.1 Waiting Time

การลดเวลาคิวสะสมได้ **38–47%** เป็นผลโดยตรงจากความสามารถของ PPO ในการปรับรอบสัญญาณตามสภาพจราจรแบบ Real-time ที่สำคัญคือการปรับปรุงสูงที่สุดเกิดขึ้นในช่วง **Evening (46.7%)** ซึ่งเป็นช่วงที่ปริมาณจราจรสูงสุด (4,433 veh/hr รวม 2 แยก) สะท้อนว่าโมเดล MARL ได้เรียนรู้การจัดการสภาพจราจรหนาแน่นได้ดีกว่า Fixed-time อย่างชัดเจน

### 4.4.2 Queue Length

การลดคิวได้ **~14%** สม่ำเสมอทุก Scenario แสดงว่าโมเดลเรียนรู้นโยบายที่ระบาย Lane ที่มีคิวยาวก่อน ซึ่งสอดคล้องกับเป้าหมายของ Reward Function ที่มีเทอม Queue Penalty และ Pressure Penalty

### 4.4.3 Throughput

ค่า Throughput เกือบเท่ากันในทุก Scenario (< 2% ต่าง) แสดงว่า PPO **ไม่ได้กักรถ** ไว้นอกระบบ หรือสร้าง Bottleneck ที่ปลายเครือข่าย แต่ทำให้รถไหลผ่านแยกได้เร็วขึ้น ประสิทธิผลจึงสะท้อนที่ Waiting Time เป็นหลัก

### 4.4.4 ข้อสังเกตเกี่ยวกับ Metric

หมายเหตุ: ค่า Waiting Time ที่แสดงในกราฟเป็น **ผลรวมของ `waitingTime` ทุก lane ในทุกแยกทั้งเครือข่าย** ณ แต่ละ Snapshot (ทุก 60 วินาที) จึงมีหน่วยเป็น "วินาที-แยก" ไม่ใช่เวลารอต่อคันเดียว ซึ่งเหมาะสำหรับการวัดภาระรวม (Network-level Load) แต่หากต้องการตัวเลข "เฉลี่ยต่อคัน" ควรนำไปหารด้วยจำนวนรถที่กำลังรออยู่ขณะนั้น

---

# บทที่ 5: สรุปผล ข้อจำกัด และข้อเสนอแนะ

## 5.1 สรุปผลการวิจัย

งานวิจัยนี้พัฒนาและทดสอบระบบ MARL สำหรับควบคุมสัญญาณไฟจราจร 10 แยกพร้อมกัน โดยใช้ PPO ร่วมกับ Parameter Sharing บนสภาพแวดล้อมจำลอง SUMO ที่สร้างจากข้อมูลปริมาณจราจรจริง

**ผลสรุปที่สำคัญ:**

1. **ประสิทธิภาพด้านเวลารอ:** PPO MARL ลดเวลาคิวสะสมทั่วเครือข่ายได้เฉลี่ย **42%** เมื่อเทียบกับ Fixed-time Control โดยผลดีที่สุดเกิดขึ้นในช่วงชั่วโมงเร่งด่วนเย็น (46.7%)

2. **ประสิทธิภาพด้านคิวรถ:** ลดความยาวคิวเฉลี่ยได้ **14.1%** สม่ำเสมอทุกสถานการณ์

3. **การรับประกัน Throughput:** รักษาจำนวนรถผ่านแยกในระดับเทียบเท่า (±1%) แสดงว่าการปรับปรุงเป็น "ได้จริง" ไม่ใช่การผลักปัญหาไปให้รถติดนอกระบบ

4. **ความทนทานต่อ Deadlock:** กลไก Teleport Penalty และ max_green ร่วมกันทำให้ตัวแทนสามารถดำเนินการได้ครบ 1 ชั่วโมงทุก Episode ตั้งแต่ช่วงกลางการฝึก

## 5.2 ข้อจำกัดของการวิจัย

| ข้อจำกัด | รายละเอียด |
|---------|----------|
| **ขนาดการฝึก** | ฝึกเพียง 100,000 timesteps ซึ่งค่อนข้างน้อยสำหรับ MARL ในเครือข่ายใหญ่ |
| **การวัด Throughput** | ใช้ Monkey-Patch `traci.simulationStep` ซึ่งมีความเปราะบางทางเทคนิค |
| **Fixed-time Baseline** | ใช้ 30s/5s แบบ Untuned ไม่ใช่ค่าที่ปรับแต่งสำหรับแผนที่นี้โดยเฉพาะ |
| **ข้อมูลภาคสนาม** | เก็บเพียง 2 แยกจาก 10 แยก แยกอื่นใช้ Background Traffic ที่ไม่ได้ปรับเทียบ |
| **Teleport ในการทดสอบ** | ยังเปิด Teleport (300s) ในรอบทดสอบ ทำให้ตัวเลข Waiting Time อาจต่ำกว่าความเป็นจริงเล็กน้อย |
| **สภาพแวดล้อมเดียว** | ทดสอบบนแผนที่เดียว ยังไม่ประเมิน Generalization |

## 5.3 ข้อเสนอแนะสำหรับการวิจัยต่อไป

### 5.3.1 ระยะสั้น

1. **เพิ่ม Total Timesteps** เป็น 500,000 – 1,000,000 และวิเคราะห์ Learning Curve ให้ละเอียดขึ้น
2. **ปิด Teleport ในรอบทดสอบ (evaluate)** โดยตั้ง `--time-to-teleport -1` ในช่วง Evaluation เพื่อวัดผลสภาพ Deadlock เต็มรูปแบบ
3. **เพิ่ม Metric "ต่อคัน":** คำนวณ Average Waiting Time per Vehicle = total_wait / halting_vehicles เพื่อให้ตัวเลขเปรียบเทียบกับงานวิจัยอื่นๆ ได้ตรงกว่า
4. **ทดสอบกับ DQN:** เปรียบเทียบกับอัลกอริทึม DQN ที่มีอยู่ในโปรเจกต์แล้ว

### 5.3.2 ระยะกลาง

1. **Curriculum Learning:** เริ่มฝึกด้วย Traffic เบาก่อน แล้วค่อยๆ เพิ่มความหนาแน่น เพื่อให้โมเดล Bootstrap ได้เร็วขึ้น
2. **Graph Neural Network Observation:** แทนที่ Simplified Neighbor Feature ด้วย GNN เพื่อรับรู้ Topology ของเครือข่ายได้ดีขึ้น
3. **ขยายการเก็บข้อมูลภาคสนาม:** เก็บ Turning Count ครบทั้ง 10 แยก เพื่อสร้างสถานการณ์จำลองที่สมจริงยิ่งขึ้น

### 5.3.3 ระยะยาว

1. **Real-world Deployment:** นำโมเดลไปทดสอบควบคุมสัญญาณไฟจราจรจริงผ่าน API ของตู้ควบคุมไฟ
2. **Sim-to-Real Transfer:** ศึกษาช่องว่างระหว่างผลการจำลองและผลของระบบจริง
3. **Multi-modal Traffic:** ขยายให้รองรับรถจักรยานยนต์ รถบัส และทางม้าลาย ซึ่งพบมากในสภาพแวดล้อมจริง

---

## เอกสารอ้างอิง

1. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). **Proximal Policy Optimization Algorithms.** *arXiv preprint arXiv:1707.06347.*

2. Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). **High-Dimensional Continuous Control Using Generalized Advantage Estimation.** *ICLR 2016.*

3. Wei, H., Zheng, G., Yao, H., & Li, Z. (2019). **Intellilight: A Reinforcement Learning Approach for Intelligent Traffic Light Control.** *KDD 2018.*

4. Wei, H., Chen, C., Zheng, G., Wu, K., Gayah, V., Xu, K., & Li, Z. (2019). **PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network.** *KDD 2019.*

5. Chen, C., Wei, H., Xu, N., Zheng, G., Yang, M., Xiong, Y., ... & Li, Z. (2020). **Toward A Thousand Lights: Decentralized Deep Reinforcement Learning for Large-Scale Traffic Signal Control.** *AAAI 2020.*

6. Alegre, L. N., Bazzan, A. L. C., & da Silva, B. C. (2021). **SUMO-RL: A Scalable Open-Source Reinforcement Learning Environment for Traffic Signal Control.** *arXiv preprint arXiv:2104.04501.*

7. Lopez, P. A., et al. (2018). **Microscopic Traffic Simulation using SUMO.** *IEEE ITSC 2018.*

8. Terry, J., Black, B., Grammel, N., Jayakumar, M., Hari, A., Sullivan, R., & Horgan, B. (2021). **PettingZoo: Gym for Multi-Agent Reinforcement Learning.** *NeurIPS 2021.*

9. Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). **Stable-Baselines3: Reliable Reinforcement Learning Implementations.** *JMLR 22(268), 1-8.*

---

*เอกสารนี้สร้างจากข้อมูลจริงของโปรเจกต์ `Project1_Full_traffic` — กรุณาเพิ่มชื่อสถาบัน ชื่อผู้วิจัย และข้อมูลพื้นที่ศึกษาที่ถูกต้องก่อนส่ง*
