"""Audio analysis: Faster-Whisper transcription with original-language text and English translation."""

from pathlib import Path

import streamlit as st

from core.config import WHISPER_DEFAULT_MODEL, WHISPER_DEVICE
from services.audio import speech_regions, transcript_mentions, whisper_transcriber
from services.media import media_processor
from storage import db_manager
import pandas as pd

from ui import case_scope
from ui.components import page_header
from ui.state import active_investigation_id, clean_text, sync_session_from_database


def _add_suggested_terms(case_id: str) -> None:
    """Append the investigator's picked suggestions to this case's vocabulary box (never automatic)."""
    key, pick_key = f"audio_vocabulary_{case_id}", f"audio_vocab_pick_{case_id}"
    current = [t for t in str(st.session_state.get(key, "")).split(",") if t.strip()]
    merged = whisper_transcriber.clean_vocabulary(current + list(st.session_state.get(pick_key) or []))
    st.session_state[key] = ", ".join(merged)
    st.session_state.setdefault("case_drafts", {})[key] = st.session_state[key]
    st.session_state[pick_key] = []


def _render_vocabulary_suggestions(case_id: str, src) -> None:
    """Graph -> audio: terms from the case evidence graph, with provenance, that the investigator may ADD."""
    from services.evidence_graph import vocabulary as VOC

    with st.expander("Suggest vocabulary from the case graph", expanded=False):
        st.caption(VOC.NOTE)
        if not st.toggle("Show suggestions", key=f"audio_vocab_suggest_{case_id}",
                         help="Builds (or reuses) this case's evidence graph and lists names, places, codes and "
                              "camera locations it holds. Nothing is added until you choose."):
            return
        try:
            from ui.state import get_evidence_graph

            rows = VOC.suggest_terms(case_id, src["source_id"], graph=get_evidence_graph(investigation_id=case_id))
        except Exception as exc:
            st.warning(f"Suggestions unavailable: {type(exc).__name__}: {exc}")
            return
        if not rows:
            st.caption("The case graph has no names, places, codes or camera locations to suggest yet.")
            return
        st.dataframe(pd.DataFrame([{
            "Term": r["term"], "Kind": r["kind"], "From": r["origin"], "Recordings": ", ".join(r["recordings"]) or "-",
            "Segments": ", ".join(r["observation_ids"][:5]) or "-", "Cameras": ", ".join(r["cameras"]) or "-",
            "Used before for this recording": "yes" if r["already_in_vocabulary"] else "no"} for r in rows]),
            hide_index=True, width="stretch")
        current = {t.strip().lower() for t in str(st.session_state.get(f"audio_vocabulary_{case_id}", "")).split(",")}
        choices = [r["term"] for r in rows if r["term"].lower() not in current]
        st.multiselect("Terms to add", choices, key=f"audio_vocab_pick_{case_id}",
                       placeholder="Choose terms that may be spoken in this recording")
        st.button("Add selected terms to the vocabulary box", key=f"btn_audio_vocab_add_{case_id}",
                  on_click=_add_suggested_terms, args=(case_id,),
                  disabled=not st.session_state.get(f"audio_vocab_pick_{case_id}"))


def _render_batch(case_id: str, model_size: str) -> None:
    """AUD-BATCH: transcribe every recording of this case as one background job."""
    from services.audio import batch_transcription as BT

    st.divider()
    jobs = BT.list_batches(case_id)
    active = next((j for j in jobs if j["status"] in BT.ACTIVE), None)
    c1, c2 = st.columns([3, 1])
    if c1.button("Transcribe all recordings of this case (background)", key=f"btn_audio_batch_{case_id}",
                 disabled=active is not None):
        terms = whisper_transcriber.clean_vocabulary(
            st.session_state.get("case_drafts", {}).get(f"audio_vocabulary_{case_id}", "").split(","))
        try:
            BT.submit_batch(case_id, model_size=model_size, device=WHISPER_DEVICE, vocabulary=terms)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            st.rerun()
    if active:
        if c2.button("Cancel batch", key=f"btn_audio_batch_cancel_{case_id}"):
            BT.cancel_batch(active["job_id"])
            st.rerun()

        @st.fragment(run_every=2.0)
        def _progress():
            job = next((j for j in BT.list_batches(case_id) if j["job_id"] == active["job_id"]), active)
            now = f" · now: {job['current']}" if job.get("current") else ""
            st.progress(job["done"] / max(1, job["total"]),
                        text=f"{job['status']}: {job['done']} of {job['total']} recording(s){now}")

        _progress()
    if jobs:
        last = jobs[0]
        with st.expander(f"Latest batch {last['job_id']}: {last['status']} ({last['done']} of {last['total']})"):
            if last.get("error"):
                st.caption(last["error"])
            if last.get("results"):
                st.dataframe(pd.DataFrame([{"Recording": r["source_name"], "Outcome": r["outcome"],
                                            "Segments": r.get("segments"), "Error": r.get("error", "")}
                                           for r in last["results"]]), hide_index=True, width="stretch")
            st.caption("Cancel takes effect between recordings: a recording being transcribed finishes first.")


def _render_speech_regions(src, case_id: str = "") -> None:
    """Saved speech regions (voice activity) and per-region languages of one recording of this case."""
    res = speech_regions.read_speech_regions(src["source_id"])
    if not res:
        return
    with st.expander(f"Speech regions: {src['source_name']} ({len(res.get('regions', []))} found)", expanded=True):
        st.caption(speech_regions.LIMITATION)
        m = st.columns(3)
        m[0].metric("Recording", f"{res['duration_s']:.1f} s")
        m[1].metric("Speech", f"{res['speech_s']:.1f} s")
        m[2].metric("Regions", len(res["regions"]))
        heard = speech_regions.languages_heard(res)
        if heard:
            st.caption(f"Languages heard (Whisper {res.get('language_model', '')}): "
                       + ", ".join(f"{h['language']} {h['seconds']} s" for h in heard))
        if res["regions"]:
            st.dataframe(pd.DataFrame([{
                "From (s)": r["start_s"], "To (s)": r["end_s"], "Length (s)": r["duration_s"],
                "Language": r.get("language") or r.get("language_note") or "",
                "Probability": r.get("language_probability"),
                "SNR (dB)": r.get("snr_db"), "Clipped %": r.get("clipped_pct"),
            } for r in res["regions"]]), hide_index=True, width="stretch")
            st.caption(speech_regions.QUALITY_NOTE)
        st.caption(f"Analysed {res.get('created_at', '')}; audio SHA-256 {str(res.get('audio_sha256', ''))[:16]}...")
        if src.get("modality") == "CCTV" and case_id and res.get("regions"):
            cctv = case_scope.observations(case_id, modality="CCTV")
            mine = cctv[cctv["Source ID"].astype(str) == str(src["source_id"])] if not cctv.empty else cctv
            detections = [{"t": r.get("Timestamp (seconds)"), "object": r.get("Object"), "id": r.get("Observation ID")}
                          for r in mine.to_dict(orient="records")]
            st.markdown("**Seen on camera during each speech region** (same recording)")
            st.caption(speech_regions.CO_OCCURRENCE_NOTE)
            st.dataframe(pd.DataFrame([{
                "From (s)": r["start_s"], "To (s)": r["end_s"], "Detections": r["detections"],
                "Objects": ", ".join(f"{k} x{v}" for k, v in r["objects"].items()) or "none",
            } for r in speech_regions.regions_with_detections(res, detections)]), hide_index=True, width="stretch")



def _render_channels(src, case_id: str) -> None:
    """AUD-CH: stereo / multichannel layout of the original recording, measured per channel (no downmix)."""
    from services.audio import channel_analysis as CH

    key = f"audio_channels_{src['source_id']}"
    with st.expander(f"Channels (stereo / multichannel): {src['source_name']}", expanded=key in st.session_state):
        st.caption(CH.NOTE)
        if st.button("Analyse channels", key=f"btn_{key}"):
            from services.gatekeeper import authorize_operation

            decision = authorize_operation(src["source_id"], "CHANNEL_ANALYSIS", case_id=case_id)
            if not decision.allowed:
                st.error(f"Gatekeeper blocked channel analysis: {decision.reason}")
                return
            try:
                st.session_state[key] = CH.analyse_channels(src["file_path"])
            except Exception as exc:
                st.error(f"Channel analysis failed: {exc}")
                return
            res = st.session_state[key]
            db_manager.log_investigator_action("Analysed audio channels", "Audio", src["source_id"],
                                               f"{res.get('channels', 0)} channel(s); "
                                               + "; ".join(p["observation"] for p in res.get("pairs", [])))
        res = st.session_state.get(key)
        if not res:
            return
        m = st.columns(3)
        m[0].metric("Channels", res.get("channels", 0))
        m[1].metric("Layout", res.get("layout") or "-")
        m[2].metric("Duration", f"{res.get('duration_s', 0)} s")
        if res.get("per_channel"):
            st.dataframe(pd.DataFrame(res["per_channel"]), hide_index=True, width="stretch")
        if res.get("pairs"):
            st.dataframe(pd.DataFrame(res["pairs"]), hide_index=True, width="stretch")
        for line in res.get("layout_observations", []):
            st.caption(line)
        if res.get("channels", 0) >= 2:
            st.caption("Transcribing each channel separately keeps the two sides of a dual-channel call apart. Each "
                       "segment is labelled with its channel, never with a person.")
            if st.button("Transcribe each channel separately", key=f"btn_{key}_transcribe"):
                from services.audio.whisper_transcriber import AUDIO_EVIDENCE_DIR

                model = st.session_state.get(f"select_whisper_size_{case_id}", "base")
                counts = []
                for ch in range(1, int(res["channels"]) + 1):
                    with st.spinner(f"Channel {ch}: extracting and transcribing..."):
                        try:
                            der = CH.extract_channel_wav(src["file_path"], ch, AUDIO_EVIDENCE_DIR / "channels",
                                                         src["source_id"])
                            rows = whisper_transcriber.transcribe_and_translate_audio(
                                audio_file_path=der["path"], source_id=src["source_id"],
                                source_name=f"{src['source_name']} (channel {ch})", camera_id=src["camera_id"],
                                model_size=model, device=WHISPER_DEVICE, channel=ch)
                        except Exception as exc:
                            st.error(f"Channel {ch}: {exc}")
                            continue
                    db_manager.assert_source_in_case(src["source_id"], case_id)
                    db_manager.save_observations_batch(rows, investigation_id=case_id)
                    db_manager.log_investigator_action(
                        "Ran speech transcription", "Audio", src["source_id"],
                        f"channel {ch} of {res['channels']}: {len(rows)} segment(s); derivative "
                        f"{der['derivative']} (SHA-256 {der['derivative_sha256'][:16]}), original unchanged")
                    counts.append(f"channel {ch}: {len(rows)} segment(s)")
                if counts:
                    st.success("Transcribed " + "; ".join(counts) + ".")


CALL_INTRO = ("Runs, in order: Gatekeeper and hash check, channel analysis, transcription (per channel when the "
              "channels carry separate activity), anonymous speaker turns, rule-based entities, topics and statements, "
              "and a summary assembled only from those findings, each line citing its segment times. Nothing here "
              "identifies a person; every result is model or rule output to check by listening. The original "
              "recording is only read; the report is saved as a derived file and audited.")


def _fmt_t(sec) -> str:
    try:
        sec = float(sec)
    except (TypeError, ValueError):
        return ""
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


def _seek_from_table(table_key: str, rows: list, start_key: str) -> None:
    """Dataframe selection callback: the selected row's start time becomes the audio player's start."""
    state = st.session_state.get(table_key)
    try:
        picked = list(state.selection.rows)
    except AttributeError:
        try:
            picked = list(state["selection"]["rows"])
        except (KeyError, TypeError):
            picked = []
    if picked and picked[0] < len(rows) and rows[picked[0]] is not None:
        st.session_state[start_key] = float(rows[picked[0]])


def _render_call_report(rep: dict, src, key: str, case_id: str) -> None:
    from services.audio import speaker_segments as SS

    start_key = f"{key}_start"
    player = st.empty()
    tabs = st.tabs(["Summary", "Transcript", "Speakers", "Statements", "Entities and leads", "Topics",
                    "Processing and limitations"])
    with tabs[0]:
        st.caption("Assembled from the extracted findings by fixed templates (no language model). Times cite the "
                   "transcript segments; use the buttons or select a table row to play from that time.")
        for i, line in enumerate(rep.get("summary", [])):
            c1, c2 = st.columns([8, 1])
            c1.markdown(f"- {clean_text(line['text'])}")
            first = next((r for r in line.get("refs", []) if r.get("start") is not None), None)
            if first and c2.button(_fmt_t(first["start"]), key=f"{key}_sum_play_{i}",
                                   help="Play from this time"):
                st.session_state[start_key] = float(first["start"])
    segs = rep.get("transcription", {}).get("segments", [])
    with tabs[1]:
        tr = rep.get("transcription", {})
        st.caption(f"Mode: {tr.get('mode')} · model: Whisper {tr.get('model')} · "
                   f"{'reused earlier transcript' if tr.get('reused') else 'transcribed in this run'} · languages: "
                   + ", ".join(f"{l['language']} ({l['segments']})" for l in tr.get("languages", []))
                   + ". The English column is machine translation; the original-language text is kept.")
        if segs:
            tkey = f"{key}_tbl_transcript"
            starts = [s.get("start") for s in segs]
            st.dataframe(pd.DataFrame([{
                "From": _fmt_t(s.get("start")), "To": _fmt_t(s.get("end")), "Speaker": s.get("speaker") or "",
                "Language": str(s.get("language") or "").upper(), "Original": s.get("original"),
                "English": s.get("translation"), "Whisper word prob. (uncalibrated)": s.get("confidence"),
                "Observation ID": s.get("observation_id")} for s in segs]),
                hide_index=True, width="stretch", key=tkey, on_select=lambda: _seek_from_table(tkey, starts, start_key),
                selection_mode="single-row",
                column_config={"Original": st.column_config.TextColumn(width="large"),
                               "English": st.column_config.TextColumn(width="large")})
        else:
            st.caption("No speech segments.")
    with tabs[2]:
        spk = rep.get("speakers")
        if not spk:
            st.warning("Speaker segmentation did not run (see Processing).")
        else:
            st.caption(f"Method: {spk['method']}. Version {spk['version']}.")
            if spk.get("segments"):
                import altair as alt

                chart = alt.Chart(pd.DataFrame(spk["segments"])).mark_bar().encode(
                    x=alt.X("start:Q", title="Seconds"), x2="end:Q", y=alt.Y("speaker:N", title=None),
                    color=alt.Color("speaker:N", legend=None),
                    tooltip=["speaker", "start", "end"]).properties(height=60 + 30 * len(spk.get("speakers", [])))
                st.altair_chart(chart, width="stretch")
            st.dataframe(pd.DataFrame([{"Label": s["label"], "Channel": s.get("channel"), "Speech (s)": s["total_s"],
                                        "Turns": s.get("segments")} for s in spk.get("speakers", [])]),
                         hide_index=True, width="stretch")
            for line in spk.get("limitations", []):
                st.caption(line)
        sim = SS.compare_speakers(case_id)
        if sim["pairs"]:
            st.markdown("**Voice similarity across this case's recordings** (measurement for review, not identity)")
            st.caption(sim["note"])
            st.dataframe(pd.DataFrame([{"Recording A": p["recording_a"], "Label A": p["speaker_a"],
                                        "Recording B": p["recording_b"], "Label B": p["speaker_b"],
                                        "Cosine similarity": p["cosine_similarity"], "Flag": p["flag"]}
                                       for p in sim["pairs"]]), hide_index=True, width="stretch")
    intel = rep.get("intel", {})
    with tabs[3]:
        st.caption("Ranked by cue phrases and entity density: a rule-based ranking, not an assessment of truthfulness, "
                   "intent or guilt.")
        for i, s in enumerate(intel.get("statements", [])[:15]):
            c1, c2 = st.columns([8, 1])
            cues = ", ".join(f"{c['category']} ('{c['matched']}')" for c in s.get("cues", [])) or "none"
            c1.markdown(f"**{_fmt_t(s['start'])}-{_fmt_t(s['end'])}** {clean_text(s.get('speaker') or '')}: "
                        f"{clean_text(s['excerpt'])}  \nscore {s['score']} · cues: {cues} · entities: "
                        f"{', '.join(s.get('entity_kinds') or []) or 'none'}")
            if s.get("start") is not None and c2.button("Play", key=f"{key}_stmt_play_{i}"):
                st.session_state[start_key] = float(s["start"])
        if not intel.get("statements"):
            st.caption("No statement matched the cue rules.")
    with tabs[4]:
        st.caption(" ".join(intel.get("limitations", [])[:2]))
        ents = intel.get("entities", [])
        if ents:
            ekey = f"{key}_tbl_entities"
            starts = [e.get("start") for e in ents]
            st.dataframe(pd.DataFrame([{"Time": _fmt_t(e.get("start")), "Kind": e["kind"], "Value": e["value"],
                                        "Speaker": e.get("speaker") or "", "Excerpt": e["excerpt"],
                                        "Text": e.get("text_field"), "Method": e["method"],
                                        "Observation ID": e["observation_id"]} for e in ents]),
                         hide_index=True, width="stretch", key=ekey, selection_mode="single-row",
                         on_select=lambda: _seek_from_table(ekey, starts, start_key))
        else:
            st.caption("No entity pattern matched.")
        if intel.get("coreferences"):
            st.markdown("**Pronoun links** (heuristic: most recent matching mention; may be wrong)")
            st.dataframe(pd.DataFrame([{"Time": _fmt_t(c.get("start")), "Pronoun": c["pronoun"],
                                        "Linked to": c["resolved_to"], "Segments back": c["segments_back"],
                                        "Excerpt": c["excerpt"]} for c in intel["coreferences"]]),
                         hide_index=True, width="stretch")
        if intel.get("repeated_entities"):
            st.markdown("**Heard in more than one recording of this case** (leads to listen to, not links)")
            st.dataframe(pd.DataFrame([{"Kind": r["kind"], "Value": r["value"], "Recordings": ", ".join(r["recordings"]),
                                        "Where": "; ".join(f"{o['recording']} {_fmt_t(o['start'])}"
                                                           for o in r["occurrences"])}
                                       for r in intel["repeated_entities"]]), hide_index=True, width="stretch")
        if intel.get("leads"):
            st.markdown("**Leads** (from the findings above; to check by listening)")
            for lead in intel["leads"][:20]:
                st.markdown(f"- {clean_text(lead['lead'])} ({lead['basis']})")
    with tabs[5]:
        topics = intel.get("topics", {})
        st.caption(intel.get("notes", {}).get("topics", ""))
        if topics.get("frequent_terms"):
            st.dataframe(pd.DataFrame([{"Term": t["term"], "Count": t["count"], "Where": "; ".join(t["segments"][:5])}
                                       for t in topics["frequent_terms"]]), hide_index=True, width="stretch")
        st.caption(intel.get("notes", {}).get("categories", ""))
        if topics.get("categories"):
            st.dataframe(pd.DataFrame([{"Category": c["category"], "Words": ", ".join(c["words"]),
                                        "Segments": len(c["segments"]),
                                        "Times": ", ".join(_fmt_t(s.get("start")) for s in c["segments"][:8])}
                                       for c in topics["categories"]]), hide_index=True, width="stretch")
    with tabs[6]:
        st.dataframe(pd.DataFrame(rep.get("processing", [])), hide_index=True, width="stretch")
        o = rep.get("original", {})
        st.caption(f"Original {o.get('file')}: SHA-256 before {str(o.get('sha256_before'))[:16]}..., after "
                   f"{str(o.get('sha256_after'))[:16]}... ({'unchanged' if o.get('unchanged') else 'CHANGED'}); "
                   f"matches registered hash: {o.get('hash_matches_registered')}. Gatekeeper: "
                   f"{rep.get('gatekeeper', {}).get('state')}.")
        st.markdown("**Uncertainty**")
        for line in rep.get("uncertainty", []):
            st.caption(line)
        st.markdown("**Limitations**")
        for line in rep.get("limitations", []):
            st.caption(line)
        import json as _json

        st.download_button("Download report (JSON)", _json.dumps(rep, indent=1, default=str).encode("utf-8"),
                           Path(rep.get("path") or "call_analysis.json").name, "application/json",
                           key=f"{key}_dl")
    playback = rep.get("playback_path")
    with player.container():
        if playback and Path(playback).is_file():
            start = float(st.session_state.get(start_key, 0.0) or 0.0)
            st.audio(str(playback), start_time=int(start))
            st.caption(f"Playing from {_fmt_t(start)} (original recording; select a time below to jump).")
        elif src.get("modality") == "CCTV":
            if st.button("Extract the audio track for playback", key=f"{key}_extract"):
                wav = media_processor.extract_audio_from_cctv(src["file_path"])
                if wav:
                    rep["playback_path"] = wav
                    st.session_state[f"{key}_playback"] = wav
                    st.rerun()
            alt_wav = st.session_state.get(f"{key}_playback")
            if alt_wav and Path(alt_wav).is_file():
                st.audio(alt_wav, start_time=int(float(st.session_state.get(start_key, 0.0) or 0.0)))
        else:
            st.caption("The recording file is not available for playback.")


def _render_call_analysis(src, case_id: str, model_size: str) -> None:
    """Investigative call analysis of the selected recording (ordered workflow, saved report, audit)."""
    from services.audio import call_analysis as CA

    key = f"audio_call_{src['source_id']}"
    reports = CA.list_reports(src["source_id"], case_id=case_id)
    with st.expander(f"Investigative call analysis: {src['source_name']}",
                     expanded=bool(reports) or key in st.session_state):
        st.caption(CALL_INTRO)
        c1, c2 = st.columns([3, 1])
        retranscribe = c2.checkbox("Transcribe again", key=f"chk_{key}_retranscribe",
                                   help="Otherwise an existing transcript of this recording is reused.")
        if c1.button("Run investigative call analysis", key=f"btn_{key}", type="primary"):
            bar = st.progress(0.0, text="Starting...")
            terms = whisper_transcriber.clean_vocabulary(
                st.session_state.get("case_drafts", {}).get(f"audio_vocabulary_{case_id}", "").split(","))
            try:
                rep = CA.run_call_analysis(src["source_id"], case_id, model_size=model_size, device=WHISPER_DEVICE,
                                           vocabulary=terms, retranscribe=retranscribe,
                                           progress=lambda m, f: bar.progress(min(1.0, max(0.0, f)), text=m))
            except PermissionError as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(f"Call analysis failed: {type(exc).__name__}: {exc}")
                return
            st.session_state[key] = rep["path"]
            sync_session_from_database()
            reports = CA.list_reports(src["source_id"], case_id=case_id)
        if not reports:
            st.caption("No call analysis report for this recording yet.")
            return
        names = [p.name for p in reports]
        pick = st.selectbox("Report", names, key=f"sel_{key}_report",
                            help="Saved reports of this recording, newest first.")
        rep = CA.read_report(reports[names.index(pick)] if pick in names else reports[0])
        if not rep or rep.get("case_id") != case_id:
            st.warning("The report could not be read.")
            return
        rep["path"] = str(reports[names.index(pick)] if pick in names else reports[0])
        _render_call_report(rep, src, key, case_id)


def _render_search_and_mentions(view: pd.DataFrame, case_id: str) -> None:
    """Search and rule-based mentions over the transcripts listed above (this case, chosen recordings)."""
    segments = [{"observation_id": r.get("Observation ID"), "recording": clean_text(r.get("Camera ID")),
                 "timestamp": clean_text(r.get("Timestamp")), "original": clean_text(r.get("Original Transcript")),
                 "translation": clean_text(r.get("English Translation"))} for r in view.to_dict(orient="records")]
    st.subheader("Search and mentions")
    query = st.text_input("Search these transcripts (word or phrase)", key=f"audio_search_{case_id}")
    if query.strip():
        hits = transcript_mentions.search_transcripts(segments, query)
        st.caption(f"{len(hits)} segment(s) contain \"{' '.join(query.split())}\".")
        if hits:
            st.dataframe(pd.DataFrame([{"Recording": h["recording"], "Time": h["timestamp"], "Original": h["original"],
                                        "English": h["translation"], "Observation ID": h["observation_id"]}
                                       for h in hits]), hide_index=True, width="stretch")
    terms = whisper_transcriber.clean_vocabulary(
        st.session_state.get("case_drafts", {}).get(f"audio_vocabulary_{case_id}", "").split(","))
    rows = transcript_mentions.find_mentions(segments, terms)
    index = transcript_mentions.mention_index(rows)
    from services.audio.transcript_topics import NOTE as TOPIC_NOTE, frequent_terms

    terms = frequent_terms(segments)
    with st.expander(f"Frequent words and phrases ({len(terms)})"):
        st.caption(TOPIC_NOTE)
        if terms:
            st.dataframe(pd.DataFrame([{
                "Term": r["term"], "Kind": r["kind"], "Count": r["count"], "Recordings": ", ".join(r["recordings"]),
                "Where": "; ".join(r["segments"][:5]) + (" ..." if len(r["segments"]) > 5 else ""),
            } for r in terms]), hide_index=True, width="stretch")
        else:
            st.caption("No word or phrase occurs at least twice.")
    with st.expander(f"Mentions in these transcripts ({len(index)} distinct)"):
        st.caption(transcript_mentions.LIMITATION)
        if not index:
            st.caption("No dates, times, money amounts, phone numbers, reference codes or vocabulary terms found.")
            return
        st.dataframe(pd.DataFrame([{"Mention": e["mention"], "Kind": e["kind"], "Recordings": ", ".join(e["recordings"]),
                                    "Occurrences": e["occurrences"], "Where": "; ".join(e["segments"])}
                                   for e in index]), hide_index=True, width="stretch")
        pairs = transcript_mentions.shared_mentions(rows)
        if pairs:
            st.markdown("**Recordings that mention the same thing** (leads to listen to, not links)")
            st.dataframe(pd.DataFrame([{"Recording A": p["recording_a"], "Recording B": p["recording_b"],
                                        "Shared mentions": ", ".join(p["shared"])} for p in pairs]),
                         hide_index=True, width="stretch")


def _transcribe(source, audio_path, label, case_id: str):
    db_manager.assert_source_in_case(source["source_id"], case_id)
    requested = st.session_state.get(f"select_whisper_size_{case_id}", WHISPER_DEFAULT_MODEL)
    model = whisper_transcriber.model_in_use(requested)   # names a substitution if the size is not installed
    terms = whisper_transcriber.clean_vocabulary(
        st.session_state.get("case_drafts", {}).get(f"audio_vocabulary_{case_id}", "").split(","))
    with st.spinner(f"Transcribing {label} with Whisper {model} on CPU..."):
        try:
            rows = whisper_transcriber.transcribe_and_translate_audio(
                audio_file_path=audio_path, source_id=source["source_id"], source_name=label,
                camera_id=source["camera_id"], model_size=requested, device=WHISPER_DEVICE, vocabulary=terms)
        except Exception as e:
            st.error(f"Transcription failed: {e}")
            return
    db_manager.assert_source_in_case(source["source_id"], case_id)
    db_manager.save_observations_batch(rows, investigation_id=case_id)
    if source["modality"] == "Audio":
        db_manager.set_processing_status(source["source_id"], "Processed", investigation_id=case_id)
    db_manager.log_investigator_action("Ran speech transcription", "Audio", source["source_id"],
                                       f"{len(rows)} segment(s), model {model}, vocabulary: {', '.join(terms) or 'none'}")
    sync_session_from_database()
    if rows:
        st.success(f"{len(rows)} speech segment(s) transcribed.")
    else:
        st.info("No speech was detected.")


def render():
    page_header(
        "Audio analysis",
        "Transcribe speech in its original language with an English translation and timestamps. Audio taken from "
        "a CCTV file shares that recording's clock, so speech can be aligned with what the camera saw.",
        eyebrow="Analysis",
    )
    case_id = active_investigation_id()
    if not case_id:
        st.info("No active investigation selected. Select or create an investigation in Evidence Upload.")
        st.page_link("ui/pages/evidence_upload.py", label="Select or create investigation", icon=":material/folder_open:")
        return

    cctv = case_scope.sources(case_id, "CCTV")
    audio = case_scope.sources(case_id, "Audio")
    if not cctv and not audio:
        st.info(f"No CCTV or audio evidence registered for investigation `{case_id}` yet.")
        st.page_link("ui/pages/evidence_upload.py", label="Upload evidence", icon=":material/upload:")
        return

    with st.container(border=True):
        options = {f"{s['camera_id']} · {s['source_name']} (audio track of video)": s for s in cctv}
        options.update({f"{s['camera_id']} · {s['source_name']}": s for s in audio})
        c1, c2 = st.columns([3, 1])
        choice = c1.selectbox("Recording", list(options), key=f"select_audio_source_{case_id}")
        c2.selectbox("Whisper model", ["tiny", "base", "small"], index=1, key=f"select_whisper_size_{case_id}",
                     help="Larger models are more accurate but slower. All run on CPU.")
        chosen_size = st.session_state.get(f"select_whisper_size_{case_id}", WHISPER_DEFAULT_MODEL)
        st.caption(f"Model that will run: Whisper {whisper_transcriber.model_in_use(chosen_size)}.")
        case_scope.case_draft(
            st.text_input, "Investigator vocabulary (optional, comma-separated)", case_id, "audio_vocabulary",
            placeholder="Names, places or terms expected in the recording",
            help="Biases recognition toward these words. It can also make Whisper hear a listed word that was "
                 "not said, so check transcripts against the audio.")
        _render_vocabulary_suggestions(case_id, options[choice])
        src = options[choice]
        if st.button("Transcribe", type="primary", key=f"btn_run_whisper_{case_id}"):
            if src["modality"] == "CCTV":
                with st.spinner("Extracting the audio track..."):
                    wav = media_processor.extract_audio_from_cctv(src["file_path"])
                if not wav:
                    st.warning(f"{src['source_name']} has no audio track.")
                else:
                    _transcribe(src, wav, f"Audio_{src['source_name']}", case_id)
            else:
                _transcribe(src, src["file_path"], src["source_name"], case_id)
        if st.button("Find speech regions", key=f"btn_speech_regions_{case_id}",
                     help="Where speech is heard (voice activity) and the language of each part, with the "
                          "installed models. Nothing identifies a speaker."):
            path = src["file_path"]
            if src["modality"] == "CCTV":
                with st.spinner("Extracting the audio track..."):
                    path = media_processor.extract_audio_from_cctv(src["file_path"])
            if not path:
                st.warning(f"{src['source_name']} has no audio track.")
            else:
                with st.spinner("Finding speech regions..."):
                    res = speech_regions.analyse_recording(src["source_id"], path, model_size=chosen_size,
                                                           device=WHISPER_DEVICE)
                db_manager.log_investigator_action(
                    "Found speech regions", "Audio", src["source_id"],
                    f"{len(res['regions'])} region(s), {res['speech_s']} s of speech in {res['duration_s']} s; "
                    f"Silero VAD; language model {res['language_model']}")
        _render_speech_regions(src, case_id)
        _render_channels(src, case_id)
        _render_call_analysis(src, case_id, chosen_size)
        _render_batch(case_id, chosen_size)

    obs = case_scope.observations(case_id, modality="Audio")
    if obs.empty:
        st.caption("No transcripts yet.")
        return
    st.subheader("Transcripts")
    sources = sorted(obs["Camera ID"].dropna().unique())
    pick = st.multiselect("Recordings", sources, default=sources, key=f"audio_filter_sources_{case_id}")
    view = obs[obs["Camera ID"].isin(pick)].copy()
    view["Language"] = view["Detected Language"].map(clean_text).str.upper()
    st.dataframe(view[["Camera ID", "Timestamp", "Language", "Original Transcript", "English Translation",
                       "Review Status", "Observation ID"]],
                 hide_index=True, width="stretch",
                 column_config={"Original Transcript": st.column_config.TextColumn(width="large"),
                                "English Translation": st.column_config.TextColumn(width="large")})
    st.download_button("Download transcripts (CSV)", view.to_csv(index=False).encode("utf-8"), f"transcripts_{case_id}.csv",
                       "text/csv", key=f"dl_transcripts_{case_id}")
    _render_search_and_mentions(view, case_id)

    # Word timings of the latest transcription of each recording in this case (derived files).
    for sid in sorted(view["Source ID"].dropna().unique()):
        timings = whisper_transcriber.read_word_timings(sid)
        if not timings or not timings.get("segments"):
            continue
        with st.expander(f"Word timings: {timings.get('audio_file', sid)} (Whisper {timings.get('model')})"):
            st.caption(f"Vocabulary used: {', '.join(timings.get('vocabulary') or []) or 'none'}. Times and "
                       f"probabilities are model output for review. Audio SHA-256 {timings.get('audio_sha256', '')[:16]}...")
            st.dataframe(pd.DataFrame([{"Segment": seg["observation_id"], **w} for seg in timings["segments"]
                                       for w in seg["words"]]), hide_index=True, width="stretch")


if __name__ == "__main__":
    render()
