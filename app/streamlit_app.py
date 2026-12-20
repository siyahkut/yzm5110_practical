"""5SAssist local demonstration. Run with Streamlit from the project root."""

import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256

import streamlit as st

from five_s_assist.demo import domain_service as domain
from five_s_assist.demo.conflict_panel import audit_selection
from five_s_assist.demo.attention_visualizer import decode, maps, preview
from five_s_assist.demo.export_service import export
from five_s_assist.demo.inference_service import Service
from five_s_assist.demo.localization import TEXT, translator
from five_s_assist.demo.model_registry import MODELS, discover, read
from five_s_assist.domain.models import EquipmentDefinition, LocalizedText, RequirementSpecification
from five_s_assist.domain.serialization import serialize_requirement
from five_s_assist.domain.validation import RULES
from five_s_assist.paths import repo_path

st.set_page_config(page_title="5SAssist", layout="wide", page_icon="🔎")
st.markdown("""<style>
[data-testid="stAppViewContainer"],[data-testid="stHeader"]{background:#f5f8fb}
[data-testid="stSidebar"]{background:#eaf1f5}
h1,h2,h3,h4,p,label,[data-testid="stMetricValue"]{color:#102d48}
.block-container{padding-top:3rem;max-width:1560px}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stMetric"]{
background:white;border:1px solid #dce5eb;border-radius:12px;padding:12px}
button[kind="primary"]{background:#006c68;color:white;border-color:#006c68}
button[kind="primary"] p{color:white}
[data-baseweb="tab"][aria-selected="true"] p{color:#006c68;font-weight:700}
</style>""", unsafe_allow_html=True)

state = st.session_state
config = read(repo_path("configs/demo/demo.json"))
languages = {"tr": "Türkçe", "en": "English"}
statuses = {"COMPLIANT": "#14633b", "NON_COMPLIANT": "#a62232",
            "INSUFFICIENT_EVIDENCE": "#895100", "NOT_APPLICABLE": "#475569"}


def fail(error):
    key = str(error)
    if "max_length" in key:
        key = "length"
    st.error(t(key if key in TEXT else "configuration" if isinstance(error, (ValueError, KeyError)) else "error"))


def reset_results():
    for k in ("last", "contrast_result", "attention_result", "live_result", "measurements"):
        state.pop(k, None)


def release():
    reset_results()
    service = state.pop("service", None)
    if service:
        service.close()


def localized(value):
    return domain.local(value, language)


def choose(label, items, selected, key, formatter=str):
    return st.selectbox(t(label), items, index=items.index(selected) if selected in items else 0,
                        key=key, format_func=formatter)


def fields(label, value, prefix):
    result = {}
    for col, lang in zip(st.columns(2), ("tr", "en")):
        value_in = getattr(value, lang, None)
        result[lang] = col.text_area(t(label) + " · " + languages[lang], value=value_in or "",
                                     key=prefix + label + lang, height=96) or None
    return result


def apply_context(new):
    state.context = new
    state.version += 1
    reset_results()
    st.rerun()


def editor():
    st.warning(t("warning"))
    instructions = [i.instruction_id for i in ctx.instructions]
    prefix = f"editor-{wid}-{state.version}-"
    options = list(domain.rules(ctx, instruction)) + [None]
    key = choose("edit", options, options[0], prefix + "key", lambda x: x or t("new"))
    old = all_rules.get(key)
    prefix += str(key) + "-"
    iid = old.instruction_id if old else instruction or instructions[0]
    a, b, c = st.columns(3)
    rid = a.text_input(t("id"), key or "", disabled=bool(old), key=prefix + "id")
    with b:
        iid = choose("instruction", instructions, iid, prefix + "inst")
    revision = c.text_input(t("instruction_revision"), inst[iid].revision, key=prefix + iid + "rev")
    supported = [q.id for q in ctx.questions if q.single_image_supported]
    qid = choose("question", supported, getattr(old, "question_id", None), prefix + "question",
                 lambda q: q + " · " + questions[q])
    predicate, operators = RULES[qid]
    a, b, c = st.columns(3)
    a.text_input(t("predicate"), predicate, disabled=True, key=prefix + qid + "pred")
    with b:
        op = choose("operator", sorted(operators), getattr(old, "operator", None), prefix + qid)
    with c:
        zone = choose("zone", [z.zone_id for z in ws.zones], getattr(old, "zone", None), prefix + "zone")
    custom = st.text_input(t("custom"), key=prefix + "custom")
    names = fields("name", None, prefix) if custom else None
    subject = custom or choose("subject", [None] + [e.equipment_id for e in ws.equipment],
                               getattr(old, "subject", None), prefix + "subject", lambda x: x or "—")
    value = getattr(old, "value", None)
    if op == "between":
        lo, hi = value if isinstance(value, tuple) else (0, 1)
        value = (st.number_input(t("min"), 0, value=lo, key=prefix + "lo"),
                 st.number_input(t("max"), 0, value=hi, key=prefix + "hi"))
    elif predicate == "quantity":
        value = st.number_input(t("value"), 0, value=value if type(value) is int else 0, key=prefix + "n")
    elif op == "matches":
        value = st.text_input(t("value"), value if isinstance(value, str) else "", key=prefix + "std")
    else:
        value = None
    texts = fields("requirement", getattr(old, "text", None), prefix)
    description = fields("description", ws.description, prefix)
    active = st.checkbox(t("applicable"), getattr(old, "applicable", True), key=prefix + "active")
    confirmed = st.checkbox(t("sync"), key=prefix + "confirm")
    a, b, c = st.columns(3)
    if a.button(t("save") if old else t("new"), type="primary"):
        if not old and rid in all_rules:
            raise ValueError("configuration")
        equipment = EquipmentDefinition(custom, LocalizedText(**names), LocalizedText(**names)) if custom else None
        rule = RequirementSpecification(rid, qid, iid, predicate, op, zone, LocalizedText(**texts),
                                        active, subject, value)
        apply_context(domain.edited(ctx, rule, revision, LocalizedText(**description), confirmed, equipment))
    if b.button(t("remove"), disabled=not old):
        apply_context(domain.remove(ctx, key))
    if c.button(t("reset")):
        apply_context(original)
    if old:
        st.caption(t("serialized"))
        show_input(key)
    st.download_button(t("download"), domain.export_context(ctx), "workspace.json", "application/json")
    raw = st.file_uploader(t("import"), type=["json"], key=prefix + "json")
    if raw and st.button(t("import")):
        apply_context(domain.imported(raw.getvalue(), original, confirmed))


def show_input(key):
    try:
        serialized = serialize_requirement(ctx, key, language=language, allow_fallback=fallback)
        st.code(serialized.text, language=None, wrap_lines=True)
        if serialized.metadata["fallbacks"]:
            st.warning(t("fallbacks") + " · " + str(serialized.metadata["fallbacks"]))
    except ValueError:
        st.warning(t("configuration"))


def picture(prefix):
    upload = st.file_uploader(t("upload"), type=["jpg", "jpeg", "png"], key=prefix + "upload")
    if upload:
        raw = upload.getvalue()
    else:
        selected = st.selectbox(t("sample"), [None] + samples[wid], key=prefix + wid,
                                format_func=lambda x: x.split("/")[-1] if x else "—")
        if not selected:
            return None, None
        raw = domain.sample(samples, wid, selected)
    try:
        return decode(raw), sha256(raw).hexdigest()
    except Exception:
        st.error(t("image"))
        return None, None


def request(model, ids, photo, attention=False):
    if photo is None or not ids:
        raise ValueError("ready")
    if "service" not in state:
        state.service = Service(device)
    with st.spinner(t("loading")):
        report, weights = state.service.audit(model, ctx, ids, language, photo, fallback, attention)
    state.measurements = report["timing"]
    return report, weights


def label(key):
    return key + " · " + localized(all_rules[key].text)


def score(value):
    return "—" if value is None else f"{value:.4f}"


def badge(status):
    st.markdown(f'<strong style="color:{statuses[status]}">{t(status)}</strong>', unsafe_allow_html=True)


def detail(row):
    status = row["decision"]
    badge(status)
    observed = status in ("COMPLIANT", "NON_COMPLIANT")
    if status != "NOT_APPLICABLE":
        st.write(t("q1"), t("yes" if observed else "no"), score(row["evidence"]))
        st.write(t("q2"), t(status) if observed else t("withheld"), score(row["compliance"]) if observed else "")
    st.info(t("action_" + status))
    if row["fallbacks"]:
        st.warning(t("fallbacks") + " · " + str(row["fallbacks"]))
    if "text_hit" in row:
        st.caption(t("text_hit") + " · " + t("yes" if row["text_hit"] else "no"))


def display(report):
    rows = report["rows"]
    counts = Counter(r["decision"] for r in rows)
    for col, key in zip(st.columns(5), ["total", *statuses]):
        col.metric(t(key), len(rows) if key == "total" else counts[key])
    table = []
    for r in rows:
        key = r["requirement"]["requirement_id"]
        status = r["decision"]
        table.append({t("id"): key, t("question"): r["question"], t("requirement"): localized(all_rules[key].text),
                      t("evidence"): score(r["evidence"]),
                      t("compliance"): score(r["compliance"]) if status in list(statuses)[:2] else "—",
                      t("status"): t(status), t("action"): t("action_" + status)})
    st.dataframe(table, hide_index=True, use_container_width=True)
    for row in rows:
        with st.expander(label(row["requirement"]["requirement_id"])):
            detail(row)
    for col, ext, content in zip(st.columns(2), ("json", "csv"), export(report, t)):
        col.download_button(ext.upper(), content, "audit." + ext, "application/json" if ext == "json" else "text/csv")


def side_by_side(items):
    for start in range(0, len(items), 3):
        group = items[start:start + 3]
        for col, (title, report, row) in zip(st.columns(len(group)), group):
            with col, st.container(border=True):
                st.subheader(title)
                if report["model"]:
                    st.caption(t("single" if report["model"] == MODELS[1] else "dual"))
                rule = row["requirement"]
                st.write(label(rule["requirement_id"]))
                st.code(f"{rule['operator']} · {rule['value'] if rule['value'] is not None else rule['zone']}")
                detail(row)
    st.info(t("changed" if len({row["decision"] for _, _, row in items}) > 1 else "unchanged"))


def saved():
    st.subheader(t("validation"))
    folder = repo_path(config["comparison"])
    try:
        result = read(folder / "comparison.json")
        if result["split"] != "val" or not all(r["split"] == "val" and r["experiment"].endswith("seed42")
                                              for r in result["rows"]):
            raise ValueError
        fields = ("model", "parameter_count", "audit_accuracy", "audit_macro_f1", "observability_macro_f1",
                  "compliance_accuracy", "insufficient_evidence_recall", "unsupported_decision_rate",
                  "false_approval_rate", "training_seconds")
        st.dataframe([{t(k): r.get(k) for k in fields} for r in result["rows"]], hide_index=True)
        with st.expander(t("validation")):
            for k in fields:
                path = folder / (k + ".png")
                if path.is_file():
                    st.image(str(path), caption=t(k))
    except (OSError, KeyError, ValueError):
        st.info(t("missing"))


with st.sidebar:
    st.title("5SAssist")
    ui = st.selectbox("Arayüz dili / Interface language", list(languages), format_func=languages.get)
    t = translator(ui)
    language = st.selectbox(t("language"), list(languages), format_func=languages.get)
    if st.button(t("refresh")):
        release()
        state.pop("available", None)
    if "available" not in state:
        state.available = discover(config["seeds"])
    available = state.available
    names = [n for n in MODELS if any(k[0] == n for k in available)]
    name = st.selectbox(t("model"), names, index=None, placeholder="—") if names else None
    seeds = [s for n, s in available if n == name]
    seed = st.selectbox(t("seed"), seeds) if seeds else None
    meta = available.get((name, seed))
    if not meta:
        st.warning(t("unavailable"))
    device = st.selectbox(t("device"), ["cpu", "auto", "cuda"],
                          format_func=lambda v: t(v) if v == "auto" else v.upper())
    st.caption(t("refresh_hint"))
    if "service" in state and state.get("device_choice") != device:
        release()
    state.device_choice = device
    if "inventory" not in state:
        try:
            state.inventory = domain.discover(config)
        except Exception:
            st.error(t("configuration"))
            st.stop()
    workspaces, samples = state.inventory
    wid = st.selectbox(t("workspace"), list(workspaces),
                       format_func=lambda k: k + " · " + localized(workspaces[k].workspace.name))
    original = workspaces[wid]
    if state.get("wid") != wid:
        state.wid, state.context, state.version = wid, original, 0
        reset_results()
    ctx = state.context
    ws = ctx.workspace
    inst = {i.instruction_id: i for i in ctx.instructions}
    instruction = st.selectbox(t("instruction"), [None, *inst], key="instruction_" + wid,
                               format_func=lambda k: k + " · " + localized(inst[k].operation) if k else t("all"))
    with st.expander(t("advanced")):
        fallback = st.checkbox(t("fallback"), value=False)
    if st.button(t("release")):
        release()
    resource_slot = st.empty()

questions = {q.id: getattr(q, "question_" + language) for q in ctx.questions}
all_rules = domain.rules(ctx)
options = list(domain.rules(ctx, instruction))
active = [k for k in all_rules if all_rules[k].applicable]
st.title("5SAssist")
st.subheader(t("subtitle"))
st.caption(t("scores"))
if state.version or state.get("mainupload") is not None:
    st.warning(t("warning"))
if name:
    st.info(t("dual" if name == MODELS[0] else "single"))
tabs = st.tabs([t(k) for k in ("audit", "edit", "counter", "attention", "compare", "tech")])
with tabs[0]:
    left, right = st.columns([5, 6], gap="large")
    with left, st.container(border=True):
        st.subheader(t("original"))
        image, identity = picture("main")
        if image:
            st.image(image, caption=f"{image.width} × {image.height}   →   448 × 448", use_container_width=True)
            if st.checkbox(t("preview")):
                st.image(preview(image, st.checkbox(t("grid"))))
    with right, st.container(border=True):
        st.subheader(localized(ws.name))
        st.caption(f"{t('workspace')} · {wid}   /   {t('revision')} {ws.revision}")
        st.write(localized(ws.description))
        with st.expander(t("workspace")):
            st.write(t("type"), ws.workspace_type)
            st.write(t("production"), ws.production_type)
            for field, items in (("equipment", ws.equipment), ("zones", ws.zones)):
                st.write(t(field), " · ".join(localized(x.name) for x in items))
            st.write(t("questions"))
            st.text("\n".join(k + " · " + v for k, v in questions.items()))
            st.write(t("instructions"))
            for i in inst.values():
                st.text(f"{i.instruction_id} · {i.revision} · {localized(i.original_text)}")
        ids, blocked = audit_selection(ctx, options, (wid, ws.revision, instruction), label, t)
        if not options:
            st.warning(t("configuration"))
        with st.expander(t("serialized")):
            for key in ids:
                show_input(key)
        stamp = (wid, state.version, instruction, tuple(ids), name, seed, device, identity, language, fallback)
        if state.get("stamp") != stamp:
            reset_results()
            state.stamp = stamp
        if st.button(t("run"), type="primary", disabled=blocked or not ids or image is None):
            state.pop("last", None)
            try:
                state.last = request(meta, ids, image)[0]
            except Exception as exc:
                fail(exc)
    if not blocked and state.get("last"):
        display(state.last)

with tabs[1]:
    try:
        editor()
    except Exception as exc:
        fail(exc)

with tabs[2]:
    mode = st.radio(t("counter"), ["sameimage", "samerule"], format_func=t, horizontal=True)
    other, other_id = None, None
    if mode == "sameimage":
        keys = st.multiselect(t("requirement"), active, format_func=label, key="contrasts")
    else:
        keys = [st.selectbox(t("requirement"), active, format_func=label, key="fixed")] if active else []
        st.write(t("second"))
        other, other_id = picture("second")
        if other:
            st.image(other, width=320)
    token = (mode, tuple(keys), other_id, ui)
    if st.button(t("contrast")):
        state.pop("contrast_result", None)
        try:
            if not keys or (mode == "sameimage" and len(keys) < 2) or (mode == "samerule" and not other):
                raise ValueError("selecttwo")
            if mode == "sameimage":
                a = request(meta, keys, image)[0]
                items = [(r["requirement"]["requirement_id"], a, r) for r in a["rows"]]
            else:
                a, b = [request(meta, keys, photo)[0] for photo in (image, other)]
                if a["image_sha256"] == b["image_sha256"]:
                    raise ValueError("selecttwo")
                items = [(t("original"), a, a["rows"][0]), (t("second"), b, b["rows"][0])]
            state.contrast_result = token, items
        except Exception as exc:
            fail(exc)
    if state.get("contrast_result") and state.contrast_result[0] == token:
        side_by_side(state.contrast_result[1])

with tabs[3]:
    st.warning(t("disclaimer"))
    if name != MODELS[0] or not active:
        st.info(t("attention_error"))
    else:
        selected = st.selectbox(t("requirement"), active, format_func=label, key="att")
        if st.button(t("heat")):
            state.pop("attention_result", None)
            try:
                report, weights = request(meta, [selected], image, True)
                state.attention_result = selected, weights
            except Exception as exc:
                fail(exc)
        if state.get("attention_result") and state.attention_result[0] == selected:
            head = st.selectbox(t("head"), [None, *range(8)], format_func=lambda k: t("mean") if k is None else str(k+1))
            opacity = st.slider(t("opacity"), 0., 1., .45)
            try:
                heat, overlay = maps(image, state.attention_result[1], head, opacity)
                for col, pic, k in zip(st.columns(3), (image, heat, overlay), ("original", "heat", "overlay")):
                    col.image(pic, caption=t(k), use_container_width=True)
            except ValueError as exc:
                fail(exc)

with tabs[4]:
    saved()
    st.divider()
    st.subheader(t("live"))
    if active and all((n, seed) in available for n in MODELS):
        fixed = st.selectbox(t("requirement"), active, format_func=label, key="live")
        if st.button(t("live")):
            state.pop("live_result", None)
            try:
                reports = [request(available[n, seed], [fixed], image)[0] for n in MODELS]
                state.live_result = fixed, [(r["model"], r, r["rows"][0]) for r in reports]
            except Exception as exc:
                fail(exc)
        if state.get("live_result") and state.live_result[0] == fixed:
            side_by_side(state.live_result[1])
    else:
        st.info(t("unavailable"))

with tabs[5]:
    if meta:
        cfg = meta["training_config"]
        for key, value in (("model", name), ("seed", seed), ("architecture", json.dumps(meta["architecture"])),
                           ("epoch", meta["epoch"]), ("parameter_count", meta["trainable_parameters"]),
                           ("thresholds", [cfg["observability_threshold"], cfg["compliance_threshold"]]
                            if name == MODELS[0] else "argmax"), ("checkpoint", meta["sha256"])):
            st.write(t(key), str(value))
        for spec in meta["feature_settings"].values():
            st.code(f"{spec['encoder']['name']} · {spec['shape']} · {spec['policy']}")
    else:
        st.warning(t("unavailable"))
    st.caption(t("warning"))

with resource_slot.container():
    st.subheader(t("resources"))
    if "service" in state:
        st.caption(f"{state.service.device} · {t('cache')} {len(state.service.cache)}/32")
    if state.get("measurements"):
        for k, v in state.measurements.items():
            st.text(f"{t(k)} · " + (t("yes" if v else "no") if isinstance(v, bool) else str(round(v, 2))))
    else:
        st.caption(t("idle"))
