from html import escape


def render(ab, drift, board, metrics, decision):
    a, b = ab["A"], ab["B"]
    va, vb = map(escape, ab["experiment"].split(":"))
    rows = "".join(
        f"<tr><th>{name}</th><td>{a[key]:.3f}</td><td>{b[key]:.3f}</td>"
        f"<td>{b[key] - a[key]:+.3f}</td></tr>"
        if a[key] is not None and b[key] is not None else f"<tr><th>{name}</th><td colspan='3'>Недостаточно классов</td></tr>"
        for key, name in [("accuracy", "Accuracy"), ("precision", "Precision"),
                          ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC")]
    )
    verdict = "Рекомендовано продвижение B" if ab["promote"] else "Сохранить A в Production"
    status = (f"После завершения эксперимента все новые запросы получает Production v{escape(decision['production'])}."
              if decision else "Только анализ. Маршрутизация и стадии моделей не менялись.")
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Titanic · Итоги эксперимента</title>
<style>
body{{margin:3rem auto;padding:0 5%;max-width:950px;font:16px/1.5 system-ui;color:#172e47}}
h1,h2{{line-height:1.2}}h2{{margin:1.7em 0 .6em}} small{{color:#166962;font-weight:bold}}
aside{{padding:1em 1.4em;background:#e4f6f1;border-left:5px solid #148378}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{padding:.42em .55em;text-align:right;border-bottom:1px solid #d5e0e6}}
th:first-child,td:first-child{{text-align:left}}thead{{background:#edf3f7}}div{{overflow:auto}}
@media print{{body{{font-size:11px;margin:0;padding:0}}table,aside{{break-inside:avoid}}}}
</style>
<small>TITANIC · ДЗ 5 · {escape(ab['trial'])}</small>
<h1>Переобучение и A/B-тест</h1>
<aside><strong>{verdict}</strong><br>Изменение accuracy составило {ab['accuracy_gain']*100:+.2f} п. п.
(p = {ab['p_value']:.4g}). Изменение recall составило {(b['recall']-a['recall'])*100:+.2f} п. п.
<br>{status}</aside>
<h2>1. Почему запустилось обучение</h2>
<p>PSI по классу билета равен <b>{drift['psi']:.4f}</b> при пороге {drift['threshold']:.2f}.
В обучающей выборке v{va} было {sum(drift['reference_counts'].values())} наблюдений,
в новом батче {sum(drift['current_counts'].values())}.</p>
<h2>2. Выбор кандидата в PyCaret</h2>
<p>Средние метрики на трёх разбиениях, сортировка по F1.</p>
<div>{board[['Model','Accuracy','AUC','Recall','Prec.','F1','Kappa','MCC']].to_html(index=False, border=0)}</div>
<p>На отдельной офлайн-выборке F1 модели A составил {metrics['production_offline_f1']:.3f},
модели B — {metrics['offline_f1']:.3f}. Кандидат прошёл проверку и получил стадию Staging.</p>
<h2>3. Результаты Flask на отложенных данных</h2>
<p>Исторические запросы, заданная доля B равна {ab['traffic_b_percent']:g}%.</p>
<table><thead><tr><th>Метрика</th><th>A · v{va} · n={a['n']}</th><th>B · v{vb} · n={b['n']}</th><th>B − A</th></tr></thead>
<tbody>{rows}</tbody></table>
<p>Матрицы ошибок в порядке [[TN, FP], [FN, TP]]<br>
A &nbsp; {a['confusion_matrix']} &nbsp; · &nbsp; B &nbsp; {b['confusion_matrix']}</p>
<p>Критерий {escape(ab['test'])} сравнивает доли верных ответов. Для продвижения нужны
рост accuracy при p &lt; {ab['alpha']}, recall не ниже A, оба класса и минимум
{ab['minimum_per_arm']} наблюдений на группу. Повторный запуск тех же строк не даёт независимых наблюдений.</p></html>"""
