export const NEURAL_TOKENS = {
  colors: {
    voidBlack: "#080B12",
    deepSpace: "#101625",
    elevatedSurface: "#151C2C",
    neuralViolet: "#9B7BFF",
    electricCyan: "#55D6E8",
    signalBlue: "#477BFF",
    memoryAmber: "#F3B969",
    primaryText: "#F4F5FA",
    secondaryText: "#9CA3B8",
    hairline: "rgba(156, 163, 184, 0.14)",
    hairlineStrong: "rgba(156, 163, 184, 0.24)",
  },
  nodeColors: {
    memory: "#F3B969", // Memory Amber for important memories
    person: "#55D6E8", // Electric Cyan for people/connections
    technology: "#9B7BFF", // Neural Violet for intelligence/tech
    course: "#477BFF", // Signal Blue
    project: "#F472B6",
    organization: "#FB923C",
    place: "#2DD4BF",
    timeline_event: "#A78BFA",
  } as Record<string, string>,
} as const;
