from classops import store


def engine(tmp_path):
    return store.get_engine(f"sqlite:///{tmp_path / 's.db'}")


def pred_row(pid, decision="review", entropy=0.5, channel="World"):
    return {"id": pid, "text_masked": f"text {pid}", "channel": channel, "label_idx": 0, "probs": {},
            "confidence": 0.5, "entropy": entropy, "ood_score": 0.0, "is_ood": False, "decision": decision,
            "model_version": "1", "status": "open"}


def test_queue_order_label_and_training_set(tmp_path):
    e = engine(tmp_path)
    store.insert_predictions(e, [pred_row("a", entropy=0.2), pred_row("b", entropy=0.9),
                                 pred_row("c", decision="auto", entropy=0.1)])
    store.add_feedback(e, "c", "correct", "Business", "recipient", "u1")  # disputed -> goes first
    assert [i["id"] for i in store.labeling_queue(e)] == ["c", "b", "a"]
    assert store.add_label(e, "c", "Business", "rev")
    assert not store.add_label(e, "missing", "Business", "rev")
    stats = store.label_stats(e)
    assert stats["labels_new"] == 1 and stats["queue_size"] == 2
    df = store.training_labels(e)
    assert list(df.label) == [2]
    store.mark_labels_used(e, "7")
    assert store.label_stats(e)["labels_new"] == 0


def test_retrain_lock(tmp_path):
    e = engine(tmp_path)
    assert not store.retrain_running(e)
    store.add_event(e, "train_started", None, {})
    assert store.retrain_running(e)
    store.add_event(e, "train", "2", {})
    assert not store.retrain_running(e)
    assert store.count_events(e, ["train"]) == {"train": 1}
