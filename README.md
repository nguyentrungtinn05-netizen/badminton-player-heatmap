# Badminton Player Heatmap

Du an phan tich video cau long de uoc luong vi tri chan van dong vien tren mat san top-view va tao heatmap khu vuc di chuyen nhieu.

Phien ban hien tai khong dung machine learning. Toan bo pipeline dang chay la xu ly anh truyen thong: chon 4 goc san, homography, tru nen, contour, lay diem chan va tich luy heatmap.

## Cau truc sau khi don gon

```text
badminton_trial.py                         code chinh
requirements.txt                           thu vien can cai
README.md                                  huong dan ngan
data/raw/test.mp4                          video test
docs/BaoCao_Heatmap_CauLong_NhomEm.docx    bao cao moi
docs/references/ToanVan_TranThanhViet_vbvak.pdf  tai lieu tham khao
```

## Cach chay nhanh

Xem truc tiep, khong luu output:

```powershell
& 'C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe' badminton_trial.py --video "data\raw\test.mp4" --preview
```

Chon 4 goc san bang chuot neu auto sai:

```powershell
& 'C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe' badminton_trial.py --video "data\raw\test.mp4" --select-points --preview
```

Luu ket qua:

```powershell
& 'C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe' badminton_trial.py --video "data\raw\test.mp4" --save-output --out-dir "output\test_run"
```

Khi dung `--save-output`, chuong trinh tao:

```text
final_result.avi
heatmap.jpg
heatmap_only.jpg
positions.csv
court_points.csv
```

## Ghi chu

- `--use-ml`, `--process`, `--no-save` chi con la co tuong thich an de lenh cu khong loi.
- Khong co model nao duoc nap trong phien ban hien tai.
- Neu can chay video moi, nen dung `--select-points` mot lan de lay toa do 4 goc san, sau do dung lai chuoi `--points`.
