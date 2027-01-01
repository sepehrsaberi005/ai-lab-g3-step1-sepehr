# پروژه مسیریاب هوشمند شهری (`City Router`)، چالش شبکه دوبعدی
**آزمایشگاه هوش مصنوعی، مخزن جامع پروژه (گام‌های ۱ تا ۹)**  
**عضو این مخزن:** سپهر صابری (کدنویسی و الگوریتم‌ها)  
**مخزن رسمی گیت‌هاب:** [https://github.com/sepehrsaberi005/ai-lab-g3-step1-sepehr](https://github.com/sepehrsaberi005/ai-lab-g3-step1-sepehr)  

---

<div dir="rtl">

## ۱. معرفی کوتاه و `PEAS`
- **مسئله:** مسیریابی از `(0,0)` به `(9,14)` در شبکه دوبعدی `10×15` با کمینه کردن هزینه ترافیک و تشخیص پیشاپیش نقشه‌های بن‌بست.
- **معیار عملکرد (`P`):** هزینه ترافیک، طول مسیر، گره‌های بازشده، `F1` و `recall` بن‌بست.
- **محیط (`E`):** ۲۰۰ نقشه دولایه (`grid` + `traffic`، `seed=42`) با ۱۲۹ نقشه حل‌پذیر (`64.5%`) و ۷۱ بن‌بست (`35.5%`).
- **عملگرها (`A`) و حسگرها (`S`):** حرکت ۴جهته و اعلام بن‌بست / مشاهده موانع و ترافیک.

## ۲. وضعیت گام‌های ۱ تا ۹ در این مخزن (شاخه `main`)

| گام | پوشه | تگ گیت | خلاصه دستاوردها |
| :---: | :---: | :---: | :--- |
| **گام ۱** | [`step1/`](step1/) | `step1` | تعریف مسئله، مؤلفه‌های `PEAS`، ویژگی‌های محیط و عامل‌های پایه |
| **گام ۲** | [`step2/`](step2/) | `step2` | نقشه دولایه (`grid` + `traffic`)، مقایسه `BFS`, `DFS`, `A*` و فایل‌های `JSON` |
| **گام ۳** | [`step3/`](step3/) | `step3` | تحلیل اکتشافی داده‌ها (`EDA`) روی ۲۰۰ نقشه و بازی `Nim` |
| **گام ۴** | [`step4/`](step4/) | `step4` | مدل پایه (`BFS` و `DummyClassifier`) و آزمایشگاه ۴ |
| **گام ۵** | [`step5/`](step5/) | `step5` | الگوریتم اصلی (`A*`, `Random Forest`, `k-means`) و آزمایشگاه ۵ |
| **گام ۶** | [`step6/`](step6/) | `step6` | کد محاسبه معیارها (`city_router_metrics.py`) + چالش کلاس سوم (خرگوش) |
| **گام ۷** | [`step7/`](step7/) | `step7` | پیاده‌سازی روش‌های دوم (`city_router_comparison.py`) + چالش آموزش نویزی |
| **گام ۸** | [`step8/`](step8/) | `step8` | استخراج خودکار نمونه‌های خطا (`city_router_error_analysis.py`) |
| **گام ۹** | [`step9/`](step9/) | `step9` / `final` | تمیزکاری، کامنت‌گذاری و پایپ‌لاین نهایی (`city_router_final_pipeline.py`) |

## ۳. خلاصه نتایج نهایی (یکدست‌شده از `10× Stratified 5-Fold CV` و ۱۲۹ نقشه حل‌پذیر)
- **مسیریابی:** `BFS = 70.04` ← **`A* (w=1.0) = 59.67`** (**`14.81%`** صرفه‌جویی، بازه ۹۵٪ `[13.24, 16.36]`)؛ `Dijkstra = 108.18` گره، `A* = 100.43` گره (`7.16%` کمتر)، `Weighted A* = 91.37` گره (`16.72%` کمتر از `BFS`).
- **پیش‌بینی بن‌بست:** `Dummy F1 = 0.000`، `k-NN = 0.764 ± 0.022`، `Decision Tree = 0.835 ± 0.014`، `Logistic Regression = 0.838 ± 0.009`، **`Random Forest = 0.863 ± 0.016`**.
- **تحلیل خطا و سوگیری:** `14` خطای `FN`، `4` خطای `FP`؛ نرخ بن‌بست از `16.67%` در چگالی کم تا `70.00%` در چگالی بالا.

## ۴. اعضای گروه ۳ (پیوندهای رسمی اصلاح‌شده)
| ردیف | نام و نام خانوادگی | نقش | پیوند مخزن GitHub | مسیر گام | تگ رسمی |
| :---: | :--- | :--- | :--- | :---: | :---: |
| ۱ | **ایلیا آزادپور** | نماینده و طراحی | `https://github.com/iliya-azadpour-256/ai-lab-g3-step1-iliya` | `/step9` | `step9` |
| ۲ | **سپهر صابری** | کدنویسی و الگوریتم‌ها | `https://github.com/sepehrsaberi005/ai-lab-g3-step1-sepehr` | `/step9` | `step9` |
| ۳ | **علی‌محمد قائدیان** | داده و ارزیابی | `https://github.com/alimghaedyan/ai-lab-g3-ghaedian` | `/step9` | `step9` |
| ۴ | **سینا محمد پورپورانی** | مستندسازی | `https://github.com/sinamohammadpour/ai-lab-g3-step1-sina` | `/step9` | `step9` |

## ۵. راهنمای اجرا از ابتدا تا انتها
```bash
conda env create -f environment.yml
conda activate ailab
# یا: pip install -r requirements.txt

python step7/city_router_comparison.py
python step8/city_router_error_analysis.py
python step9/city_router_final_pipeline.py
jupyter notebook step9/city_router_final_report.ipynb
```

</div>
