# پروژه مسیریاب هوشمند شهری (`City Router`) — چالش شبکه دوبعدی
**آزمایشگاه هوش مصنوعی — مخزن جامع پروژه**  
**عضو این مخزن:** سپهر صابری (مسئول کدنویسی و الگوریتم‌ها (Coding & Algorithms))  
**مخزن رسمی گیت‌هاب:** [https://github.com/sepehrsaberi005/ai-lab-g3-step1-sepehr](https://github.com/sepehrsaberi005/ai-lab-g3-step1-sepehr)  

---

<div dir="rtl">

## ۱. معماری تک‌مخزنی و وضعیت گام‌های ۱ تا ۴
تمامی مراحل پروژه در همین مخزن پوشه‌بندی و با تگ‌های رسمی گیت ثبت شده‌اند:

| گام | پوشه | تگ گیت | خلاصه دستاوردها |
| :---: | :---: | :---: | :--- |
| **گام ۱** | [`step1/`](step1/) | `step1` | تعریف مسئله، مؤلفه‌های PEAS، ویژگی‌های محیط و عامل‌های پایه |
| **گام ۲** | [`step2/`](step2/) | `step2` | نقشه دولایه (`grid` + `traffic`)، مقایسه `BFS`, `DFS`, `A*` و فایل‌های JSON |
| **گام ۳** | [`step3/`](step3/) | `step3` | تحلیل اکتشافی داده‌ها (`EDA`) روی ۲۰۰ نقشه و بازی `Nim` با چالش `Smart B` |
| **گام ۴** | [`step4/`](step4/) | `step4` | مدل پایه (`BFS` و `DummyClassifier`)، ارزیابی اولیه، ثبت محدودیت‌ها و چالش مقایسه متریک‌های فاصله `k-NN` (`manhattan`, `euclidean`, `chebyshev`) + `F1` |

---

## ۲. نقش‌های گروه ۳ در گام چهارم (اسلاید ۳۱)

| ردیف | عضو گروه ۳ | نقش تخصصی | تسک گام ۴ | مستند اختصاصی در `step4/notes/` |
| :---: | :--- | :--- | :--- | :--- |
| ۱ | **ایلیا آزادپور** | نماینده و طراحی | انتخاب `baseline` و معیار مقایسه + گزارش نماینده | `baseline_and_metric_design_spec.md` |
| ۲ | **سپهر صابری** | کدنویسی و الگوریتم‌ها | پیاده‌سازی `baseline` و چالش متریک فاصله | `baseline_implementation_spec.md` |
| ۳ | **قاعدیان** | داده و ارزیابی | اجرای ارزیابی اولیه + چالش `range(10)` | `initial_evaluation_report.md` |
| ۴ | **سینا محمد پورپورانی** | مستندسازی | ثبت نتایج و محدودیت‌ها + چالش `max_depth` | `results_and_limitations_report.md` |

> **مالکیت این مخزن:** تمام مستندات اختصاصی و تفسیرهای این مخزن به‌طور مستقل توسط **سپهر صابری** با زاویه دید نقش ایشان نگاشته شده است ([`step4/notes/baseline_implementation_spec.md`](step4/notes/baseline_implementation_spec.md)).

---

## ۳. ساختار پوشه‌بندی مخزن (Folder Hierarchy)
```text
.
├── step1/                         # گام اول (تگ step1): تعریف مسئله، PEAS و عامل‌های پایه
├── step2/                         # گام دوم (تگ step2): محیط دولایه و الگوریتم‌های جستجو
├── step3/                         # گام سوم (تگ step3): تحلیل اکتشافی داده‌ها (EDA) و چالش Nim
├── step4/                         # گام چهارم (تگ step4): مدل‌های پایه و ارزیابی اولیه
│   ├── city_router_baseline.ipynb # نوت‌بوک مدل پایه مسیریابی و دسته‌بندی بن‌بست
│   ├── lab4_nim_ml_sklearn.ipynb  # نوت‌بوک کلاس ۴ + چالش متریک‌های فاصله k-NN و F1
│   ├── baseline.ipynb             # نام مستعار استاندارد برای city_router_baseline.ipynb
│   ├── lab4.ipynb                 # نام مستعار استاندارد برای lab4_nim_ml_sklearn.ipynb
│   ├── README.md                  # راهنمای فنی گام چهارم
│   ├── GROUP_SUBMISSION_STEP4.md  # گزارش رسمی گروه ۳ برای گام چهارم
│   ├── data/                      # مجموعه داده ۲۰۰ نقشه شهری
│   │   └── city_router_dataset.csv
│   └── notes/
│       ├── baseline_implementation_spec.md # مستند فنی کدنویسی سپهر صابری
│       └── risks_step4.md                  # تحلیل ریسک‌های الگوریتمی گام چهارم
├── GROUP_SUBMISSION_STEP3.md      # گزارش تحویل گام سوم
├── GROUP_SUBMISSION_STEP4.md      # گزارش تحویل گام چهارم
├── requirements.txt               # پکیج‌ها و وابستگی‌های پایتون
├── .gitignore                     # فایل‌های نادیده‌گرفته‌شده
└── README.md                      # راهنمای کلی مخزن
```

---

## ۴. راهنمای اجرای کدهای گام چهارم
```bash
# ۱. فعال‌سازی محیط و نصب وابستگی‌ها
conda activate ailab
pip install -r requirements.txt

# ۲. اجرای مدل پایه و ارزیابی اولیه مسیریاب شهری
jupyter notebook step4/city_router_baseline.ipynb

# ۳. اجرای نوت‌بوک یادگیری نظارت‌شده Nim با چالش متریک‌های فاصله
jupyter notebook step4/lab4_nim_ml_sklearn.ipynb
```

</div>
