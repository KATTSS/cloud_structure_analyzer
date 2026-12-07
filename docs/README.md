# Курсовой отчёт

Текст отчёта редактируется в `main.typ`, титульный лист — в `Title.typ`, список источников — в `bibliography.bib`. Иллюстрации складывайте в `img/` и указывайте путь относительно `main.typ`, например `image("img/result.png")`.

Сборка из корня проекта

```sh
typst compile --root docs --font-path docs/fonts docs/main.typ docs/report.pdf
```

Typst использует установленные в системе Times New Roman, Courier New, TeX Gyre Termes Math и XITS Math. GOST Type B для рамок доступен в `fonts/`.
