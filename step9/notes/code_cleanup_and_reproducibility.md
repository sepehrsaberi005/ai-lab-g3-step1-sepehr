# مستند تمیزکاری کد و بازتولیدپذیری، گام نهم
**نویسنده:** سپهر صابری (کدنویسی و الگوریتم‌ها)  
**فایل پایپ‌لاین نهایی:** [`city_router_final_pipeline.py`](../city_router_final_pipeline.py)

---

<div dir="rtl">

### ۱. اقدامات تمیزکاری و استانداردسازی کد
- حذف وابستگی به مسیرهای نسبی شکننده با `os.path.dirname(os.path.abspath(__file__))`.
- افزودن کامنت فارسی و داک‌استرینگ روشن برای تمام توابع کلیدی.
- یکپارچه‌سازی `scipy>=1.10.0` در `environment.yml` و `requirements.txt`.
- افزودن ۵ تست `assert` خودکار در `run_final_pipeline()`:
  1. `len(rdf) == 200`
  2. `len(ok) == 129`
  3. `np.allclose(ok["dijk_cost"], ok["astar_cost"])`
  4. `(ok["astar_cost"] <= ok["bfs_cost"]).all()`
  5. `(ok["wastar_cost"] >= ok["astar_cost"]).all()`

### ۲. نتیجه اجرای پایپ‌لاین نهایی
تمام تست‌های `assert` با موفقیت گذرانده شدند و چهار نمودار نهایی در `step9/figures/` ذخیره شدند.

</div>
