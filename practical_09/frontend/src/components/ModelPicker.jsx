import React, { useEffect, useRef, useState } from "react";
import { Check, ChevronDown, ChevronUp, Cpu } from "lucide-react";
import { modelDisplayName, modelShortName } from "../lib/format";

export default function ModelPicker({ models, value, onChange, disabled }) {
  const [open, setOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const wrapRef = useRef(null);

  const options = [
    { value: "", label: "Auto", sub: "Fallback order", active: false },
    ...models.map((model) => ({
      value: model.label,
      label: modelDisplayName(model.label),
      sub: `${model.provider} · ${model.model}`,
      active: model.active,
    })),
  ];

  useEffect(() => {
    if (!open) return undefined;
    function handlePointerDown(event) {
      if (wrapRef.current && !wrapRef.current.contains(event.target)) {
        setOpen(false);
      }
    }
    document.addEventListener("mousedown", handlePointerDown);
    return () => document.removeEventListener("mousedown", handlePointerDown);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const selected = options.findIndex((option) => option.value === value);
    setActiveIndex(selected >= 0 ? selected : 0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, value]);

  function choose(nextValue) {
    onChange(nextValue);
    setOpen(false);
  }

  function handleKeyDown(event) {
    if (disabled) return;
    if (event.key === "Escape") {
      setOpen(false);
      return;
    }
    if (!open && ["ArrowUp", "ArrowDown", "Enter", " "].includes(event.key)) {
      event.preventDefault();
      setOpen(true);
      return;
    }
    if (!open) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setActiveIndex((index) => Math.min(index + 1, options.length - 1));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActiveIndex((index) => Math.max(index - 1, 0));
    } else if (event.key === "Enter") {
      event.preventDefault();
      choose(options[activeIndex]?.value ?? "");
    }
  }

  const chipLabel = value ? modelShortName(value) : "Auto";

  return (
    <div className="model-picker" ref={wrapRef} onKeyDown={handleKeyDown}>
      <button
        type="button"
        className="model-chip"
        onClick={() => setOpen((isOpen) => !isOpen)}
        disabled={disabled}
        aria-haspopup="menu"
        aria-expanded={open}
        title={value ? modelDisplayName(value) : "Auto fallback order"}
      >
        <Cpu size={13} />
        <span className="model-chip-label">{chipLabel}</span>
        {open ? <ChevronUp size={12} className="chevron" /> : <ChevronDown size={12} className="chevron" />}
      </button>

      {open && (
        <div className="model-menu" role="menu" aria-label="Select model">
          <div className="model-menu-header">Model</div>
          {options.map((option, index) => (
            <button
              key={option.value || "auto"}
              type="button"
              role="menuitemradio"
              aria-checked={option.value === value}
              className={[
                "model-option",
                option.value === value ? "selected" : "",
                index === activeIndex ? "keyboard-active" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              onMouseEnter={() => setActiveIndex(index)}
              onClick={() => choose(option.value)}
            >
              <span className="model-option-main">
                <span className="model-option-name">{option.label}</span>
                <span className="model-option-sub">{option.sub}</span>
              </span>
              {option.active && <span className="active-dot" title="Currently active" />}
              {option.value === value && <Check size={14} className="check" />}
            </button>
          ))}
          {models.length === 0 && (
            <div className="model-empty">No models configured. Add provider keys to .env.</div>
          )}
        </div>
      )}
    </div>
  );
}
