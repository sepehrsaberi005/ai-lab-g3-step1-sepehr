# اجرای یک‌مرحله‌ای تحویل گام ۶: نصب کتابخانه‌ها، کامیت، پوش و تگ
# استفاده: در PowerShell داخل پوشه ریپو بزن:  .\submit_step6.ps1
if (-not (Test-Path ".git")) { Write-Host "این پوشه ریپوی گیت نیست. اول وارد پوشه ریپو شو (cd ...)." -ForegroundColor Red; exit 1 }
if (-not (Test-Path "step6")) { Write-Host "پوشه step6 پیدا نشد. محتویات زیپ را داخل ریشه ریپو بریز." -ForegroundColor Red; exit 1 }
pip install -r step6/requirements.txt
git add -A
git commit -m "step6: evaluation and lab6 challenge"
git push
git tag step6
git push origin step6
Write-Host "تمام شد. تگ step6 پوش شد." -ForegroundColor Green
