"""Station Audit selection only. Counterfactual controls have separate state."""

from hashlib import sha256

import streamlit as st

from five_s_assist.demo.requirement_conflicts import detect, resolve


def audit_selection(context, options, scope, label, t):
    state = st.session_state
    if state.get("audit_scope") != scope:
        state.audit_scope = scope
        state.audit_ids = options[:1]
        state.pop("audit_removed", None)
    # Preserve IDs even if localized widget labels change. Callbacks run
    # before the next widget construction, never mutate a rendered widget.
    state.audit_picker = [k for k in state.audit_ids if k in options]

    def changed():
        state.audit_ids = list(state.audit_picker)
        state.pop("audit_removed", None)

    ids = st.multiselect(t("requirement"), options, format_func=label,
                         key="audit_picker", on_change=changed)
    removed = state.pop("audit_removed", None)
    if removed:
        st.success(t("removed_selection") + " " + ", ".join(removed))
    groups = detect(context, ids)
    if not groups:
        return ids, False

    st.error(t("detected_conflicts"))
    catalog = {r.requirement_id: r for r in context.requirements}
    token = sha256(repr((scope, ids)).encode()).hexdigest()
    keep = []
    for index, group in enumerate(groups):
        with st.container(border=True):
            st.write(t("conflict_" + group.predicate))
            for key in group.ids:
                rule = catalog[key]
                st.text(label(key))
                value = "" if rule.value is None else str(rule.value)
                st.caption(f"{rule.subject} · {rule.zone} · {rule.operator} {value}")
            if len(group.ids) == 1:
                st.warning(t("impossible_rule"))
            keep.extend(st.multiselect(t("choose_keep"), group.ids, format_func=label,
                                       key=f"keep_{token}_{index}"))
    try:
        remaining, removed = resolve(context, ids, keep)
    except ValueError as error:
        remaining, removed = None, []
        if keep:
            st.warning(t(str(error)))
    if removed:
        st.info(t("will_remove") + " " + ", ".join(removed))

    def apply_selection():
        state.audit_ids = remaining
        state.audit_removed = removed
        state.pop("last", None)
        state.pop("measurements", None)

    st.button(t("resolve_conflicts"), disabled=remaining is None, on_click=apply_selection,
              key="resolve_" + token)
    return ids, True
