# پروژه مسیریاب هوشمند شهری (`City Router`) — چالش شبکه دوبعدی
**آزمایشگاه هوش مصنوعی — مخزن جامع پروژه**  
**عضو این مخزن:** سپهر صابری (مسئول کدنویسی و الگوریتم‌ها (Coding & Algorithms))  
**مخزن رسمی گیت‌هاب:** [https://github.com/sepehrsaberi005/ai-lab-g3-step1-sepehr](https://github.com/sepehrsaberi005/ai-lab-g3-step1-sepehr)  

---

<div dir="rtl">

## ۱. معماری تک‌مخزنی و وضعیت گام‌های ۱ تا ۵
تمامی مراحل پروژه در همین مخزن پوشه‌بندی و با تگ‌های رسمی گیت ثبت شده‌اند:

| گام | پوشه | تگ گیت | خلاصه دستاوردها |
| :---: | :---: | :---: | :--- |
| **گام ۱** | [`step1/`](step1/) | `step1` | تعریف مسئله، مؤلفه‌های PEAS، ویژگی‌های محیط و عامل‌های پایه |
| **گام ۲** | [`step2/`](step2/) | `step2` | نقشه دولایه (`grid` + `traffic`)، مقایسه `BFS`, `DFS`, `A*` و فایل‌های JSON |
| **گام ۳** | [`step3/`](step3/) | `step3` | تحلیل اکتشافی داده‌ها (`EDA`) روی ۲۰۰ نقشه و بازی `Nim` با چالش `Smart B` |
| **گام ۴** | [`step4/`](step4/) | `step4` | مدل پایه (`BFS` و `DummyClassifier`)، ارزیابی اولیه و چالش‌های `lab4` |
| **گام ۵** | [`step5/`](step5/) | `step5` | الگوریتم اصلی (`Traffic-Aware A*`, `Random Forest`, `k-means`) و `lab5` با چالش تنظیم پارامتر `k` همسایه (`1..15`) و رسم منحنی `RMSE` |

---

## ۲. نقش‌های گروه ۳ در گام پنجم

| ردیف | عضو گروه ۳ | نقش تخصصی | تسک گام ۵ | مستند اختصاصی در `step5/notes/` |
| :---: | :--- | :--- | :--- | :--- |
| ۱ | **ایلیا آزادپور** | نماینده و طراحی | شبه‌کد و طراحی الگوریتم اصلی + گزارش نماینده | `algorithm_design_and_pseudocode.md` |
| ۲ | **سپهر صابری** | کدنویسی و الگوریتم‌ها | پیاده‌سازی کامل الگوریتم اصلی و چالش تنظیم `k` | `main_algorithm_implementation_spec.md` |
| ۳ | **قاعدیان** | داده و ارزیابی | ارزیابی کمی در برابر Baseline و چالش میانگین خوشه | `evaluation_and_benchmark_report.md` |
| ۴ | **سینا محمد پورپورانی** | مستندسازی | توضیح الگوریتم، تفسیر سه‌گانه و چالش `TF-IDF` | `algorithm_documentation_and_report.md` |

---

## ۳. راهنمای اجرای گام پنجم
```bash
pip install -r requirements.txt
jupyter notebook step5/city_router_main_algorithm.ipynb
jupyter notebook step5/lab5_recommender_clustering.ipynb
```

</div>
