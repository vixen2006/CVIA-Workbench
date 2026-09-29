// Categorical colour assignment. Colour follows the entity (component / class name), never its rank.
// The five slots (--s1..--s5) were validated for colour-vision-deficiency separation on both theme surfaces.

const SLOTS = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)"];

// Known risk components (spec §3.1) and object classes get fixed slots; unknown names are assigned in order of
// first appearance and keep that slot for the rest of the session.
const fixed = new Map([
  ["repeated_pattern", 0],
  ["label_consistency", 1],
  ["near_duplicates", 2],
  ["ood", 3],
  ["structural", 4],
]);
const classFixed = new Map([
  ["vehicle", 0],
  ["aircraft", 1],
  ["building", 2],
  ["storage_tank", 3],
]);
const dynamic = new Map();
const classDynamic = new Map();

export function componentColor(name) {
  if (fixed.has(name)) return SLOTS[fixed.get(name)];
  if (!dynamic.has(name)) dynamic.set(name, dynamic.size % SLOTS.length);
  return SLOTS[dynamic.get(name)];
}

export function classColor(label) {
  const k = String(label ?? "");
  if (classFixed.has(k)) return SLOTS[classFixed.get(k)];
  if (!classDynamic.has(k)) classDynamic.set(k, (4 + classDynamic.size) % SLOTS.length);
  return SLOTS[classDynamic.get(k)];
}

export const TONE_COLOR = {
  accept: "var(--accept)",
  review: "var(--review)",
  quarantine: "var(--quarantine)",
  info: "var(--info)",
  muted: "var(--faint)",
  accent: "var(--accent)",
};
