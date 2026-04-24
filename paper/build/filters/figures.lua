-- figures.lua — deterministic figure placement.
--
-- Replaces center-images.lua. Each figure is emitted as
--
--    \needspace{<H>em}
--    \begin{figure}[H]\centering
--      <image>
--      \caption*{<caption>}
--    \end{figure}
--
-- where <H> is computed from the image's natural size (from
-- build/figure-sizes.lua) and the explicit `width=NN%` attribute in the
-- markdown, plus a caption-height estimate based on caption char count.
--
-- `\needspace{H em}` from the needspace package: if fewer than H ems
-- remain on the current page, break to next page.
-- `[H]` from the float package: place exactly here — no deferral, no
-- shuffling, no bleed past page margin.
--
-- Combined: figure either fits on the current page, or is pushed to the
-- top of the next page atomically. Never split, never overflow.

-- ---------------------------------------------------------------------------
-- Load precomputed figure sizes. Filter runs from paper/ so paths are
-- relative to that dir.
local ok, SIZES = pcall(dofile, 'build/figure-sizes.lua')
if not ok then
  io.stderr:write('figures.lua: could not load build/figure-sizes.lua — run `python scripts/dump_figure_sizes.py figures/ > build/figure-sizes.lua`\n')
  SIZES = {}
end

-- ---------------------------------------------------------------------------
-- Tunables.

-- Worst-case linewidth in pt (neurips/iclr = 5.5in × 72 = 396pt).
-- Using the smaller of the venue linewidths overestimates image height
-- slightly for draft/arxiv, which is the safe direction.
local LINEWIDTH_PT = 396.0

-- Font size (pt) used for em conversion.
local EM_PT = 10.0

-- Caption rendering: caption text is set in \small (9pt) in a minipage
-- that is 88% of linewidth minus the 6% margins on each side → usable
-- width ≈ 0.88 * 396 * 0.88 ≈ 306pt. At 9pt font and ~0.52 pt per char,
-- a full line holds roughly 95 characters.
local CAPTION_CHARS_PER_LINE = 95
local CAPTION_LINE_HEIGHT_PT = 11.0  -- leading at 9pt font

-- Fixed vertical padding inside figure env (title, spacing above caption,
-- caption label, below-figure skip).
local FIG_PAD_PT = 22.0

-- Extra safety margin on top of the computed needspace.
local SAFETY_EM = 2

-- ---------------------------------------------------------------------------
-- Helpers.

local function parse_width_attr(img)
  -- Pandoc Lua Image: img.attributes behaves like a k→v map.
  local attrs = img.attributes
  if attrs == nil then return 1.0 end
  local w = attrs.width or attrs['width']
  if w == nil then return 1.0 end
  local pct = w:match('^(%d+%.?%d*)%%$')
  if pct then return tonumber(pct) / 100.0 end
  -- Bare fraction, \linewidth, or inch units — fall back to full width.
  return 1.0
end

local function caption_char_count(block)
  -- Flatten a pandoc Para block to a plain text length estimate.
  local n = 0
  local function walk(inlines)
    for _, inl in ipairs(inlines) do
      if inl.t == 'Str' then
        n = n + #inl.text
      elseif inl.t == 'Space' or inl.t == 'SoftBreak' then
        n = n + 1
      elseif inl.content then
        walk(inl.content)
      end
    end
  end
  walk(block.content)
  return n
end

local function compute_needspace_em(image_path, width_frac, caption_block)
  local size = SIZES[image_path]
  local img_h_pt
  if size then
    img_h_pt = size.h * (width_frac * LINEWIDTH_PT / size.w)
  else
    -- Unknown image — assume a modest 200pt to avoid blocking builds,
    -- and warn.
    io.stderr:write(string.format(
      'figures.lua: no size entry for %s — emitting without height-check\n',
      image_path))
    img_h_pt = 200.0
  end

  local cap_h_pt = 0
  if caption_block then
    local chars = caption_char_count(caption_block)
    local lines = math.ceil(chars / CAPTION_CHARS_PER_LINE)
    cap_h_pt = lines * CAPTION_LINE_HEIGHT_PT
  end

  local total_pt = img_h_pt + cap_h_pt + FIG_PAD_PT
  local total_em = math.ceil(total_pt / EM_PT) + SAFETY_EM
  return total_em
end

-- ---------------------------------------------------------------------------
-- AST walker.

local function is_image_para(b)
  if b == nil or b.t ~= 'Para' then return false end
  if #b.content == 1 and b.content[1].t == 'Image' then return true end
  if #b.content == 2
     and b.content[1].t == 'Image'
     and (b.content[2].t == 'SoftBreak' or b.content[2].t == 'LineBreak') then
    return true
  end
  return false
end

local function is_caption_para(b)
  if b == nil or b.t ~= 'Para' then return false end
  local first = b.content[1]
  if first == nil then return false end
  if first.t == 'Strong' then return true end
  if first.t == 'Str' and first.text:match('^Figure$') then return true end
  if first.t == 'Str' and first.text:match('^Figure%.?$') then return true end
  return false
end

function Pandoc(doc)
  local new_blocks = pandoc.List()
  local i = 1
  while i <= #doc.blocks do
    local b = doc.blocks[i]
    local nxt = doc.blocks[i+1]

    if is_image_para(b) then
      local img = b.content[1]
      local path = img.src
      local width_frac = parse_width_attr(img)

      local caption_block = is_caption_para(nxt) and nxt or nil
      local need_em = compute_needspace_em(path, width_frac, caption_block)

      new_blocks:insert(pandoc.RawBlock('latex',
        string.format('\\needspace{%dem}', need_em)))
      new_blocks:insert(pandoc.RawBlock('latex',
        '\\begin{figure}[H]\\centering'))
      new_blocks:insert(pandoc.Para({ img }))
      if caption_block then
        new_blocks:insert(pandoc.RawBlock('latex', '\\caption*{'))
        new_blocks:insert(caption_block)
        new_blocks:insert(pandoc.RawBlock('latex', '}'))
      end
      new_blocks:insert(pandoc.RawBlock('latex', '\\end{figure}'))

      i = i + (caption_block and 2 or 1)
    else
      new_blocks:insert(b)
      i = i + 1
    end
  end
  doc.blocks = new_blocks
  return doc
end
