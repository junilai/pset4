"use strict";

const $ = (s) => document.querySelector(s);
const fmt = new Intl.NumberFormat("es-EC", { maximumFractionDigits: 3 });
const percent = new Intl.NumberFormat("es-EC", { style: "percent", maximumFractionDigits: 1 });
const n = (x) => x == null ? "—" : fmt.format(x);
const pct = (x) => x == null ? "—" : percent.format(x);
let usuario, panel, schema;

function element(tag, value, clase) {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  if (clase) node.className = clase;
  return node;
}

async function api(path, data) {
  const headers = { Accept: "application/json" };
  if (data !== undefined) {
    headers["Content-Type"] = "application/json";
    if (usuario?.csrf) headers["X-CSRF-Token"] = usuario.csrf;
  }
  const res = await fetch(path, { method: data === undefined ? "GET" : "POST",
    headers, body: data === undefined ? undefined : JSON.stringify(data), credentials: "same-origin" });
  const json = await res.json();
  if (!res.ok) {
    if (res.status === 401 && path !== "/sesion") sesion(null);
    const msg = Array.isArray(json.detail)
      ? json.detail.map(item => [item.loc.slice(1).join("."),item.msg].filter(Boolean).join(" · ")).join(" / ")
      : json.detail;
    throw new Error(msg || "La solicitud no pudo completarse.");
  }
  return json;
}

function sesion(identidad) {
  usuario = identidad;
  for (const id of ["#app", "#navega", "#salir"]) $(id).hidden = !identidad;
  $("#acceso").hidden = !!identidad;
  $("#clave").value = "";
  if (identidad) {
    $("#sesion").textContent = identidad.nombre + " · " + identidad.rol;
    $("#permiso").textContent = identidad.rol === "operador"
      ? "La consulta se registra con identificador, hora y versión."
      : "Tu cuenta puede revisar resultados. Para consultar, solicita el rol operador.";
    $("#enviar").disabled = identidad.rol !== "operador";
    vista("resumen");
    actualizar();
    prepararFormulario().catch(err => { $("#permiso").textContent = err.message; });
  }
}

function vista(id) {
  for (const name of ["resumen", "consulta", "guia"]) {
    const visible = name === id;
    $("#" + name).hidden = !visible;
    const button = $('[data-view="' + name + '"]');
    if (visible) button.setAttribute("aria-current", "page"); else button.removeAttribute("aria-current");
  }
  const box = $("#" + id);
  box.classList.remove("reveal");
  requestAnimationFrame(() => box.classList.add("reveal"));
}

async function actualizar() {
  $("#estado").textContent = "Cargando resultados…";
  try {
    const [data, modelo] = await Promise.all([api("/tablero"), api("/modelo")]);
    panel = data;
    panel.lotes.sort((a,b) => a.desde.localeCompare(b.desde));
    $("#mode").textContent = modelo.modo === "champion" ? "Modelo activo · t+3" : "Regla de respaldo";
    $("#version").textContent = modelo.version ? "Versión " + modelo.version : "Sin versión activa";
    const anterior = $("#lote").value;
    const sels = panel.lotes.map(item => new Option(item.lote + (item.inducido ? " · deriva" : ""), item.lote));
    $("#lote").replaceChildren(...sels);
    $("#lote").disabled = !sels.length;
    if (sels.length) $("#lote").value = panel.lotes.some(x => x.lote === anterior) ? anterior : panel.lotes.at(-1).lote;
    pintar();
  } catch (err) { $("#estado").textContent = err.message; }
}

function filas(id, data) {
  $(id).replaceChildren(...data.map(row => {
    const tr = element("tr");
    for (const [i, valor] of row.entries()) tr.append(element(i ? "td" : "th", valor));
    return tr;
  }));
}

function pintar() {
  const lote = panel.lotes.find(item => item.lote === $("#lote").value);
  $("#estado").textContent = !lote ? "Los lotes aparecerán después de ejecutar la simulación y el monitoreo."
    : lote.maduro ? "Etiquetas disponibles para todo el lote." : "Etiquetas pendientes. Se incorporan al madurar el horizonte t+3.";
  $("#rango").textContent = lote ? lote.desde + " a " + lote.hasta + (lote.inducido ? " · Deriva inducida" : "") : "";
  const m = lote?.desempeno || {}, s = lote?.sistema || {};
  const cupo = $("#criterio").value === "cupo";
  $("#criterio-nota").textContent = cupo
    ? "Cada tramo semanal dentro del lote usa el cupo de la regla. Sin puntuaciones completas, el modelo aparece como no disponible."
    : "Cada método usa su propio umbral y puede emitir una cantidad diferente de alertas.";
  $("#kpis").replaceChildren(...[
    ["Predicciones", n(s.volumen), "Cantones × días"],
    ["Cambio en omisiones", pct(cupo ? m.reduccion_fn_cupo : m.reduccion_fn),
      cupo ? "Con el mismo cupo de alertas" : "Frente a la regla estacional"],
    ["Latencia p95 de lote", s.p95_ms == null ? "—" : n(s.p95_ms) + " ms", "Inferencia amortizada por fila"],
    ["Cobertura de etiquetas", pct(lote?.cobertura_target), "Observaciones conciliadas"],
  ].map(([label,valor,nota]) => {
    const box = element("article", null, "box kpi");
    box.append(element("span",label), element("strong",valor), element("span",nota));
    return box;
  }));
  $("#metricas").replaceChildren(...[
    ["Latencia p50", s.p50_ms == null ? "—" : n(s.p50_ms) + " ms"],
    ["Latencia HTTP p50 / p95", s.http_p95_ms == null ? "—" : n(s.http_p50_ms) + " / " + n(s.http_p95_ms) + " ms"],
    ["Solicitudes HTTP", n(s.solicitudes_http)],["Errores 4xx / 5xx",s.solicitudes_http ? pct(s.tasa_4xx)+" / "+pct(s.tasa_5xx) : "—"],
    ["PR-AUC",n(m.pr_auc)],["Precisión de la alerta", pct(m.precision)],
    ["Proporción de picos", pct(m.prevalencia)],
    ["PR-AUC / proporción de picos", n(m.pr_auc_sobre_prevalencia)],
    ["Alertas del modelo / regla", m.cupo_alertas == null ? "—" : n(m.alertas_modelo) + " / " + n(m.cupo_alertas)],
    ["Revisar refuerzo",pct(lote?.tasas_decision?.revisar_refuerzo_preventivo)],
    ["Mantener planificación",pct(lote?.tasas_decision?.mantener_planificacion)],
    ["Revisión sin datos",pct(lote?.tasas_decision?.revision_manual_sin_datos)],
  ].flatMap(([label,value]) => [element("dt",label), element("dd",value)]));
  $("#histograma").replaceChildren(...(lote?.histograma || []).map((valor,index,series) => {
    const row = element("div");
    const meter = element("meter");
    const label = index*10 + "–" + (index*10+10) + "%";
    meter.max = Math.max(1,...series); meter.value = valor; meter.setAttribute("aria-label","Probabilidad "+label);
    row.append(element("span", label),meter,element("span",n(valor)));
    return row;
  }));
  filas("#deriva", (lote?.deriva || []).slice().sort((a,b) => b.psi-a.psi)
    .map(x => [x.feature,n(x.psi),pct(x.faltantes_pct),pct(x.fuera_rango_pct),pct(x.nuevas_pct)]));
  filas("#regiones", Object.entries(lote?.subgrupos || {}).map(([key,r]) =>
    [key,n(r.evaluadas),n(r.pr_auc),pct(r.tasa_alerta),n(r.fn_modelo)]));
  filas("#historial", panel.lotes.map(x => {
    const r = x.desempeno;
    const re = panel.reentrenamientos.find(y => y.lote === x.lote);
    const alertas = panel.alertas.filter(a => a.lote === x.lote);
    return [x.lote,x.version,n(r.pr_auc),n(r.fn_modelo),n(r.fn_baseline),n(r.fn_modelo_cupo),
      alertas.length ? alertas.map(a => a.tipo).join(", ") : "—",re?.estado || "—"];
  }));
  const avisos = panel.alertas.filter(a => a.lote === lote?.lote);
  $("#alertas").replaceChildren(...(avisos.length ? avisos.map(a => {
    const li = element("li");
    li.append(element("strong", a.severidad.toUpperCase()+" · "+a.tipo),element("div",a.detalle),element("small",a.accion));
    return li;
  }) : [element("li", lote ? "Este lote no tiene alertas registradas." : "Aún no hay alertas.")]));
  dibujar(panel.lotes, lote?.lote, cupo ? "fn_modelo_cupo" : "fn_modelo");
}

$("#criterio").addEventListener("change", () => { if (panel) pintar(); });

function dibujar(lotes, elegido, metrica) {
  const canvas = $("#grafico"), g = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height, base = h - 51;
  g.clearRect(0,0,w,h);
  const max = Math.max(1,...lotes.map(x => Math.max(x.desempeno[metrica] || 0,x.desempeno.fn_baseline || 0)));
  const alertados = new Set(panel.alertas.map(a => a.lote));
  const revisados = new Set(panel.reentrenamientos.map(r => r.lote));
  g.font = "14px Segoe UI, sans-serif"; g.textAlign = "right";
  for (let j=0; j<=4; j++) {
    const y = base-j*(base-22)/4;
    g.fillStyle = "#425c66"; g.fillText(Math.round(j*max/4),38,y+4);
    g.strokeStyle = "#d4e0dc"; g.beginPath(); g.moveTo(45,y); g.lineTo(w-8,y); g.stroke();
  }
  const paso=(w-56)/Math.max(1,lotes.length), bar=Math.min(24,paso*.28);
  for (const [i,lote] of lotes.entries()) {
    const x=48+(i+.5)*paso;
    if (lote.lote===elegido) { g.fillStyle="#d5efe9";g.fillRect(x-paso/2+1,12,paso-2,base); }
    if (lote.maduro) {
      const a=(lote.desempeno[metrica]||0)/max*(base-22);
      const b=(lote.desempeno.fn_baseline||0)/max*(base-22);
      if (lote.desempeno[metrica] != null) { g.fillStyle="#007d69";g.fillRect(x-bar-2,base-a,bar,a); }
      g.fillStyle="#bea25a";g.fillRect(x+2,base-b,bar,b);
    }
    g.textAlign="center";g.fillStyle="#193e45";g.fillText(lote.lote,x,base+22);
    const marcas = [alertados.has(lote.lote) ? "A" : "", revisados.has(lote.lote) ? "R" : ""].filter(Boolean);
    if (marcas.length) g.fillText(marcas.join(" / "),x,base+41);
  }
  if (!lotes.length) { g.textAlign="center";g.fillStyle="#425c66";g.fillText("Sin lotes procesados",w/2,h/2); }
}

const LABELS = {
  cod_canton:"Código de cantón", region:"Región", fecha:"Fecha de observación",
  dia_semana:"Día de la semana", dow_obj:"Día objetivo", mes_obj:"Mes objetivo",
  n_emergencias:"Total de emergencias", n_seguridad_ciudadana:"Seguridad ciudadana",
  n_gestion_sanitaria:"Gestión sanitaria", n_transito_movilidad:"Tránsito y movilidad",
  n_servicios_municipales:"Servicios municipales", n_gestion_siniestros:"Gestión de siniestros",
  n_servicio_militar:"Servicio militar", n_gestion_riesgos:"Gestión de riesgos",
  n_sin_servicio:"Sin servicio asignado", lag_1d:"Emergencias hace 1 día",
  lag_7d:"Emergencias hace 7 días", lag_14d:"Emergencias hace 14 días",
  lag_28d:"Emergencias hace 28 días", media_prev_7d:"Promedio de últimos 7 días",
  media_prev_28d:"Promedio de últimos 28 días", prom_4_mismo_dia:"Promedio del mismo día",
  tendencia_7_28:"Tendencia 7 / 28 días", es_feriado:"Feriado actual", es_feriado_obj:"Feriado objetivo",
};
const calendario = ["dia_semana","dow_obj","mes_obj"];
function campo(id) { return document.getElementById("campo_" + id); }
async function prepararFormulario() {
  if (schema) return;
  schema = (await api("/contrato")).properties;
  const nombres = ["fecha","cod_canton","region", ...Object.keys(schema).filter(x => !["fecha","cod_canton","region"].includes(x))];
  for (const key of nombres) {
    const prop = schema[key], label = element("label",LABELS[key] || key.replaceAll("_"," "));
    const input = element(prop.enum ? "select" : "input");
    input.id = "campo_" + key; input.name = key; input.required = true;
    if (prop.enum) input.replaceChildren(...prop.enum.map(x => new Option(x,x)));
    else {
      input.type = prop.format === "date" ? "date" : prop.type === "string" ? "text" : "number";
      if (prop.pattern) input.pattern = prop.pattern;
      if (prop.minimum != null) input.min = prop.minimum;
      if (prop.maximum != null) input.max = prop.maximum;
      if (prop.type === "number") input.step = "any";
      if (calendario.includes(key)) input.readOnly = true;
    }
    label.append(input); $("#campos").append(label);
  }
  campo("fecha").addEventListener("change",calcularCalendario);
}
function calcularCalendario() {
  if (!campo("fecha").value) return;
  const a=new Date(campo("fecha").value+"T00:00:00Z");
  const b=new Date(a.getTime()+3*86400000);
  const ISO = d => d.getUTCDay() || 7;
  campo("dia_semana").value=ISO(a);campo("dow_obj").value=ISO(b);campo("mes_obj").value=b.getUTCMonth()+1;
}
$("#ejemplo").addEventListener("click", () => {
  if (!schema) return;
  const datos={fecha:"2026-07-10",cod_canton:"1701",region:"Sierra",n_emergencias:120,n_seguridad_ciudadana:70,n_gestion_sanitaria:28,n_transito_movilidad:15,n_servicios_municipales:4,n_gestion_siniestros:2,n_servicio_militar:0,n_gestion_riesgos:1,n_sin_servicio:0,lag_1d:114,lag_7d:125,lag_14d:108,lag_28d:115,media_prev_7d:116.5,media_prev_28d:114.7,prom_4_mismo_dia:122.25,tendencia_7_28:1.016,es_feriado_obj:0,es_feriado:0};
  for (const [key,value] of Object.entries(datos)) campo(key).value=value;
  calcularCalendario();
});
$("#prediccion").addEventListener("submit", async event => {
  event.preventDefault();
  if (!schema) return;
  $("#enviar").disabled=true; $("#resultado").textContent="Consultando…";
  try {
    const payload = Object.fromEntries(Object.entries(schema).map(([key,prop]) => [key,
      ["number","integer"].includes(prop.type) ? Number(campo(key).value) : campo(key).value]));
    const r = await api("/predecir",payload);
    const mensajes={revisar_refuerzo_preventivo:"Revisar refuerzo preventivo",mantener_planificacion:"Mantener planificación",revision_manual_sin_datos:"Revisión manual por falta de datos"};
    $("#resultado").replaceChildren(element("strong",mensajes[r.decision]),...[
      "Fecha objetivo " + r.fecha_objetivo,"Probabilidad " + pct(r.probabilidad),
      "Versión " + r.version_modelo,"Latencia " + n(r.latencia_ms) + " ms",
      r.respaldo ? "Se aplicó la regla de respaldo." : "Resultado del modelo activo.",
    ].map(x=>element("p",x)),element("code",r.id_prediccion));
  } catch (err) { $("#resultado").textContent=err.message; }
  finally { $("#enviar").disabled=usuario?.rol!=="operador"; }
});
$("#login").addEventListener("submit", async event => {
  event.preventDefault();
  const button=event.submitter;button.disabled=true;$("#error").textContent="";
  try { sesion(await api("/sesion",{usuario:$("#usuario").value.trim(),clave:$("#clave").value})); }
  catch(err) { $("#error").textContent=err.message; } finally { button.disabled=false; }
});
$("#mostrar").addEventListener("click", (event) => {
  const ver=$("#clave").type==="password";$("#clave").type=ver?"text":"password";
  event.currentTarget.textContent=ver?"Ocultar":"Mostrar";event.currentTarget.setAttribute("aria-pressed",String(ver));
});
$("#salir").addEventListener("click", async () => {
  try { await api("/salir",{});sesion(null);$("#usuario").focus(); } catch (err) { $("#estado").textContent=err.message; }
});
$("#refresh").addEventListener("click",actualizar);
$("#lote").addEventListener("change",pintar);
for (const b of document.querySelectorAll("[data-view]")) b.addEventListener("click",()=>vista(b.dataset.view));
api("/sesion").then(sesion).catch(()=>sesion(null));
