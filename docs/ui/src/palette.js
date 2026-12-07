'use strict'
// The colour of each kind of node, shared by every component and by the build, so that a label
// has one colour on every component of a site. The build gives each label of the graph schema a
// colour of PALETTE in the order of the sorted labels (`colourMap`), and puts that map into each
// block; a label missing from it gets one by hash. Colour never carries meaning alone: every
// legend and panel names the label.

const PALETTE = ['#4C8EDA', '#F79767', '#57C7E3', '#F16667', '#D9C8AE', '#8DCC93', '#ECB5C9', '#FFC454',
  '#DA7194', '#569480', '#C990C0', '#A5ABB6']

// A node's kind: its most specific label, the last one (a Statement:Fact is a Fact).
function primaryLabel (labels) {
  return (labels && labels.length) ? labels[labels.length - 1] : '(no label)'
}

function colourMap (labels) {
  const map = {}
  ;[...new Set(labels)].sort().forEach((label, i) => { map[label] = PALETTE[i % PALETTE.length] })
  return map
}

function colourOf (label, map) {
  if (map && map[label]) return map[label]
  let hash = 0
  for (const ch of label || '') hash = (hash * 31 + ch.charCodeAt(0)) >>> 0
  return PALETTE[hash % PALETTE.length]
}

module.exports = { PALETTE, primaryLabel, colourMap, colourOf }
