# tfex-quant-analytics

เครื่องมือวิเคราะห์ตลาด **TFEX SET50** ก่อนเปิดตลาด (**Pre-market Radar**) ด้วย `pre_market_radar.py` ดึงข้อมูล EOD และ Intraday จากฐานข้อมูล **Turso (libSQL)** มาคำนวณ Gamma Exposure (GEX), Walls, Max Pain, Realized Volatility (RV), Rolling Intraday Volume Profile และสร้างทั้ง **สรุปแผนเทรดบน Telegram** และ **Interactive Plotly Dashboard บน GitHub Pages**

---

## 1. โครงสร้างโปรเจกต์

```text
tfex-quant-analytics/
├── .github/workflows/
│   ├── premarket_radar.yml     # รัน radar + deploy GitHub Pages (workflow_dispatch + external trigger)
│   └── tests.yml               # CI: Python 3.11, pytest -q + smoke test (--test --no-telegram)
├── .env.example                # ตัวอย่างตัวแปรแวดล้อม (ห้าม commit .env)
├── requirements.txt            # numpy, scipy, pandas, plotly, requests, python-dotenv, tfex-common (SHA pin)
├── requirements-dev.txt        # + pytest==9.2.0
├── pre_market_radar.py         # สคริปต์วิเคราะห์หลัก, สร้าง HTML dashboard & Telegram briefing
├── public/                     # โฟลเดอร์ปลายทางสำหรับ index.html (GitHub Pages, generated)
└── test_*.py                   # 11 ไฟล์ unit tests รวม 104 tests
```

> **Dependencies หลัก:** `numpy==2.4.6`, `scipy==1.17.1`, `pandas==3.1.1`, `plotly==7.1.0`, `requests==2.34.2`, `python-dotenv==1.2.4` และ `tfex-common @ git+https://github.com/met37818-stack/tfex-common.git@281d4253e718325d55f560632c3380c39f502446`

---

## 2. ผลลัพธ์ของระบบ (Outputs)

### 2.1 ข้อความสรุปบน Telegram (`generate_thai_trading_playbook`)
ส่งเป็น **ข้อความ HTML แบบกระชับ 2 ส่วน** (`<= 4,096` ตัวอักษร ตัดแบบ HTML-safe ด้วย `_sanitize_truncated_html`) พร้อมลิงก์ไปยัง `DASHBOARD_URL`:
1. **`สรุปแผนเทรด (ส่วนสำคัญ)`:**
   - แผนระดับราคา Tactical Levels รอบ **`Futures Ref ± 25 จุด`** (ขยายได้ถึง `±35 จุด` หรือ strike ถัดไป)
   - ค่าธรรมเนียมและ slippage ของ Futures ที่ล็อกไว้ในโค้ด: **`0.50 จุด`** (`0.30` round-turn fee + `0.20` half-spread slippage) พร้อมคำเตือน **`⚠️ ไม่คุ้มเสี่ยง`** เมื่อ Net R:R `< 1:1`
   - Regime การจัดวาง Gamma: `Positive Gamma`, `Neutral / Transitional Gamma` (`|F - flip| <= 3.0`), `Negative Gamma` (เน้นแผน breakout + half-size fade), และ `unknown` (`is_positive_gamma = None` เมื่อไม่พบ flip ในช่วง `[F-75, F+75]`)
   - เงื่อนไขหยุด/เปลี่ยนแผน (`งดเทรด` / `เปลี่ยนแผน`) และรายการ **`ยังไม่พร้อม`** (ข้อมูลที่ยังไม่ครบ)
2. **`ข้อมูลประกอบ`:**
   - ข้อมูลสัญญาถัดไป (`next_series_info`: settlement, spread เทียบ front, % OI รายไตรมาส)
   - บริบท IV–RV (`rv_context` และข้อความ `±1.0` vol pt; ส่วน `compute_intraday_rv` & Chart 2 ใช้เกณฑ์ `IV Premium ≥ +3.0 vol pts`)
   - ตัวกรองสัญญาณรบกวน `FLOW_NEUTRAL_OI_PCT = 0.005` (`0.5%` ของ OI)
   - Rolling Intraday Volume Profile (POC/VAH/VAL) ต้องมีวันเต็ม (`>= 310` นาทีที่ไม่ซ้ำ) อย่างน้อย **`VOLUME_PROFILE_MIN_DAYS = 5`** วันก่อนแสดงผล

> **ข้อสังเกต:** ผลวิเคราะห์เชิงลึกบางส่วน เช่น Foreign 60D Cost Basis / Z-Score / 5D Divergence, Strike Footprint (ΔOI/ΔIV), Greeks Edge (25Δ skew/Vanna/Charm) และ Volume Profile Confluence ถูกคำนวณและแสดงใน **Dashboard / stdout** (ไม่ได้พิมพ์ลงข้อความ Telegram ทั้งหมด)

### 2.2 Interactive GitHub Pages Dashboard (`public/index.html`)
- สร้างไฟล์ HTML แบบ standalone ฝัง Plotly.js (`5` กราฟ + กล่อง `Key Takeaways`) และเขียนแบบ atomic ด้วย `tempfile.mkstemp` + `os.replace()` (ทำงานเมื่อ `write_public_index=True` ในโหมดปกติ)
- ไฟล์ชั่วคราว `premarket_report_{trade_date}.html` (ตรวจรูปแบบด้วย regex `^\d{4}-\d{2}-\d{2}$`) จะถูกลบทิ้งอัตโนมัติใน `finally:` หลังจบงานเสมอ

---

## 3. Database Schema, Auto-Migration & Indexes

### 3.1 ตารางที่สร้างและดูแลโดย `init_analytics_tables()` (รันหลังผ่าน duplicate guard)

| ตาราง | Primary Key | คอลัมน์และหน้าที่ |
|---|---|---|
| `analytics_premarket_log` | `trade_date` | `futures_ref`, `atm_iv`, `gamma_flip`, `call_wall`, `put_wall`, `max_pain`, `foreign_regime`, `sent_at_bkk` (กันส่งซ้ำ) |
| `daily_realized_vol` | `trade_date` | `rv_annualized`, `bar_count`, `updated_at_bkk` (บันทึกเฉพาะวันที่มี `bar_count >= 310`) |
| `daily_futures_volume_profile` | `(trade_date, symbol)` | `bar_count` (จำนวนแถวดิบ), `minute_count` (จำนวนนาทีไม่ซ้ำสำหรับเช็ก `>= 310`), `max_captured_at_bkk`, `fingerprint` (`"{sum_vol:.6f}\|{sum_last:.6f}"`), `profile_json`, `updated_at_bkk` |

- **Auto-Migration (`daily_futures_volume_profile`):** ตรวจผ่าน `PRAGMA table_info(daily_futures_volume_profile)` และรัน `ALTER TABLE ... ADD COLUMN` แยก `try/except` ทีละคอลัมน์สำหรับ `fingerprint TEXT` และ `minute_count INTEGER` (จับ `duplicate column` แยกกันเพื่อไม่ให้คอลัมน์แรกชนแล้วข้ามคอลัมน์ที่สอง; แถวเก่าที่ `minute_count IS NULL` จะ fallback ไป `bar_count`)
- **Composite Indexes ที่สร้างให้อัตโนมัติ (3 ตัว):**
  - `idx_eod_futures_series_ser_date ON eod_futures_series(series, trade_date)`
  - `idx_eod_investor_types_cat_date ON eod_investor_types(category, trade_date)`
  - `idx_daily_vp_sym_date ON daily_futures_volume_profile(symbol, trade_date)`
- **ตาราง Upstream ที่อ่าน:** `eod_futures_series`, `eod_options_series`, `eod_options_greeks` (มี fallback คำนวณ Black-76 สดหากขาด), `eod_thor_rates`, `eod_investor_types`, `eod_market_stats`, `futures_snapshots`, `spot_snapshots`

---

## 4. Environment Variables

คัดลอก `.env.example` เป็น `.env` (โหลดเฉพาะ `.env` ใน repo นี้เท่านั้น ไม่ไปโหลดจาก sibling repo):

| ตัวแปร | บังคับ | ค่าเริ่มต้น | หมายเหตุ |
|---|---|---|---|
| `TURSO_DATABASE_URL` | ใช่ (ยกเว้น `--test`) | `""` | `libsql://...` หรือ `https://...` (ต้องคู่กับ `TURSO_AUTH_TOKEN`) |
| `TURSO_AUTH_TOKEN` | ใช่ (ยกเว้น `--test`) | `""` | Read/Write JWT token |
| `TELEGRAM_BOT_TOKEN` | ไม่ | `""` | จำเป็นสำหรับการส่ง Telegram และบันทึก `analytics_premarket_log` (หากไม่ใส่ `--no-telegram`) |
| `TELEGRAM_CHAT_ID` | ไม่ | `""` | ใช้คู่กับ `TELEGRAM_BOT_TOKEN` |
| `DASHBOARD_URL` | ไม่ | `https://met37818-stack.github.io/tfex-quant-analytics/` | ต้องขึ้นต้น `https://` ไม่งั้น fallback ค่า default |
| `FEE_PER_SIDE_THB` *(transitive)* | ไม่ | `20.0` | มาจาก `tfex_common.constants` ตอน import (ต้อง finite `>= 0`); ตัว `pre_market_radar.py` เองใช้ค่าคงที่ `0.50` pts สำหรับ futures friction |

> **พฤติกรรม THOR:** หากค่าดอกเบี้ยใน DB เกิน `THOR_MAX_PCT = 25.0`, `tfex_common.thor` จะ raise `ValueError` แล้ว `pre_market_radar.py` จะจับ error พิมพ์ warning และ fallback ไปใช้ `r = 0.015` (`"FALLBACK"`)

---

## 5. CLI Flags, Execution Guards & ตัวอย่างใช้งาน

`pre_market_radar.py` รองรับ **3 flags** *(**ไม่มี `--date` flag** — วันที่ `t_0` และ `t_minus_1` จะถูกดึงจาก 2 `trade_date` ล่าสุดใน `eod_futures_series` เสมอ)*:

| Flag | ความหมาย |
|---|---|
| `--test` | รัน offline ด้วยข้อมูลจำลอง (`S50Z26`/`S50H27`, `futures_ref=918.5`), ไม่แตะ Turso และไม่เขียน `public/index.html`; ตรวจหัวข้อบังคับใน HTML แล้วลบไฟล์ชั่วคราวใน `finally:` |
| `--no-telegram` | ข้ามการส่ง Telegram: ในโหมดปกติจะ **ยังคง commit `analytics_premarket_log`**; ในโหมด `--test` จะกันไม่ให้ยิงข้อความจำลองออก Telegram จริง |
| `--force` | ข้าม **ทั้ง** holiday/weekend guard (`is_trading_day`) **และ** duplicate `trade_date` guard (`analytics_premarket_log`) |

**กฎการ commit `analytics_premarket_log`:**
- ส่ง Telegram สำเร็จ → commit log
- ส่ง `--no-telegram` → commit log
- ส่ง Telegram ล้มเหลว → **ไม่ commit log** และ exit `1`
- ไม่ใส่ `--no-telegram` แต่ **ขาด Telegram credentials** → ข้ามการส่ง **และไม่ commit log**

```bash
# 1. ทดสอบแบบ offline ปลอดภัย (แนะนำเสมอ — กันส่งแจ้งเตือนจำลองถ้ามี .env)
python pre_market_radar.py --test --no-telegram

# 2. รันจริงเชื่อม Turso แต่ยังไม่ส่ง Telegram (จะเขียน public/index.html และ commit log)
python pre_market_radar.py --no-telegram

# 3. บังคับรันใหม่ในวันหยุดหรือวันที่เคยส่งไปแล้ว
python pre_market_radar.py --force

# 4. รันชุดทดสอบทั้งหมด (11 ไฟล์, 104 tests)
pip install -r requirements-dev.txt
python -m pytest -q
```

> **คำเตือน:** การรัน `python pre_market_radar.py --test` **โดยไม่ใส่ `--no-telegram`** จะส่งข้อความจำลองออก Telegram จริงทันทีหากมี `TELEGRAM_BOT_TOKEN` และ `TELEGRAM_CHAT_ID` อยู่ใน `.env`

---

## 6. GitHub Actions & Security

- **`.github/workflows/premarket_radar.yml`:**
  - Trigger: **`workflow_dispatch` เท่านั้น** (รับ input `force_run` boolean default `false`; native `schedule` ถูกถอดออกใน commit `690bdef` เพื่อคุมรอบรันผ่าน external trigger เช่น `cron-job.org`)
  - Concurrency group `"pages"` (`cancel-in-progress: false`), แยก 2 jobs เพื่อ least-privilege และ SHA-pinned Actions:
    1. `run-radar` (`permissions: contents: read`, `timeout-minutes: 30`): รัน `pre_market_radar.py`, อัปโหลด `public/` artifact และมี fallback Telegram alert (`curl -K -` ผ่าน stdin) เมื่อ failure/cancelled
    2. `deploy` (`permissions: pages: write, id-token: write`, `environment: github-pages`, `timeout-minutes: 10`): deploy `public/index.html` ขึ้น GitHub Pages
- **`.github/workflows/tests.yml`:** รัน `python -m pytest -q` และ smoke test `python pre_market_radar.py --test --no-telegram`
- **Security Hardening:** `_redact_err()` ซ่อน URL/JWT/Bearer/bot token/secret ใน log, escape HTML ทุกฟิลด์ด้วย `html.escape` / `_esc_html`, และตรวจรูปแบบ `trade_date` ด้วย regex ก่อนตั้งชื่อไฟล์
