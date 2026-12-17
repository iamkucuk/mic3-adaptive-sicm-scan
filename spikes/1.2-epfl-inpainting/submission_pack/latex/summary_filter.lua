-- Pandoc Lua filter for SUMMARY_2PAGE.md -> summary.tex
-- Keeps SUMMARY_2PAGE.md as the single text source; all layout, float placement,
-- numbering, cross-referencing, table formatting, and citation matching live here.

-- Figures at full text width (1.0\textwidth) to maximize print legibility of embedded labels.
-- Trims (left bottom right top) only cut white margin; no side trims, so labels print at the size
-- print_size.py checks (8.6 in canvas -> 6.85 in text width).
-- Trimming removes only pure-white outer matplotlib margins without modifying PNG files.
local FIG_OPTS = {
  [1] = "width=1.0\\textwidth,trim=0bp 1.5bp 0bp 3bp,clip",
  [2] = "width=1.0\\textwidth,trim=0bp 1.5bp 0bp 6bp,clip",
  [3] = "width=1.0\\textwidth,trim=0bp 5bp 0bp 6bp,clip",
}
local DEFAULT_FIG_OPTS = "width=1.0\\textwidth"

local KNOWN_REFS = {
  ayar = "ayar",
  godaliyadda = "godaliyadda",
  gu = "gu",
  novak = "novak",
  wang = "wang",
  ye = "ye",
  zheng = "zheng",
}

local function trim(s)
  return (s:gsub("^%s+", ""):gsub("%s+$", ""))
end

local function inlines_to_latex(inlines)
  local doc = pandoc.Pandoc({ pandoc.Plain(inlines) })
  local s = trim(pandoc.write(doc, "latex"))
  -- Convert Unicode up/down arrows cleanly to math arrows for pdflatex
  s = s:gsub("\226\134\145", "$\\uparrow$")
  s = s:gsub("\226\134\147", "$\\downarrow$")
  return s
end

-- Replace "Figure N" and "Table N" (numeric N only; leaves "Table S2" untouched)
-- with LaTeX cross-references Figure~\ref{fig:N} and Table~\ref{tab:N}.
local function link_refs_in_inlines(inlines)
  local out = pandoc.List()
  local i = 1
  local n = #inlines
  while i <= n do
    local cur = inlines[i]
    if cur.t == "Str" and (cur.text == "Figure" or cur.text == "Table")
       and i + 2 <= n
       and inlines[i + 1].t == "Space"
       and inlines[i + 2].t == "Str" then
      local num, rest = inlines[i + 2].text:match("^(%d+)(.*)$")
      if num then
        local prefix = (cur.text == "Figure") and "fig" or "tab"
        out:insert(pandoc.RawInline("latex", cur.text .. "~\\ref{" .. prefix .. ":" .. num .. "}"))
        if rest and rest ~= "" then
          out:insert(pandoc.Str(rest))
        end
        i = i + 3
      else
        out:insert(cur)
        i = i + 1
      end
    elseif cur.t == "Str" then
      -- Convert ASCII minus before digits (e.g. "[-0.639,") into math minus while keeping digits intact
      local s = cur.text
      if s:match("%-?%d") and s:find("%-%d") and not s:find("%d%-%d") and not s:find("[A-Za-z]%-") then
        local replaced = s:gsub("(%-%d+%.?%d*)", "$%1$")
        out:insert(pandoc.RawInline("latex", replaced))
      else
        out:insert(cur)
      end
      i = i + 1
    elseif cur.t == "Strong" then
      out:insert(pandoc.Strong(link_refs_in_inlines(cur.content)))
      i = i + 1
    elseif cur.t == "Emph" then
      out:insert(pandoc.Emph(link_refs_in_inlines(cur.content)))
      i = i + 1
    else
      out:insert(cur)
      i = i + 1
    end
  end
  return out
end

-- Strip leading "Figure N." / "Figure N:" from figure caption inlines
local function strip_figure_prefix(inlines)
  if #inlines >= 3
     and inlines[1].t == "Str" and inlines[1].text == "Figure"
     and inlines[2].t == "Space"
     and inlines[3].t == "Str" and inlines[3].text:match("^%d+[%.%:]$") then
    local rest = pandoc.List()
    local start_idx = 4
    if start_idx <= #inlines and inlines[start_idx].t == "Space" then
      start_idx = start_idx + 1
    end
    for j = start_idx, #inlines do
      rest:insert(inlines[j])
    end
    return rest
  end
  return inlines
end

-- Detect a standalone "**Table N.** ..." caption paragraph
local function extract_table_caption(block)
  if block.t ~= "Para" or #block.content == 0 then
    return nil
  end
  local first = block.content[1]
  if first.t == "Strong" then
    local strong_txt = trim(pandoc.utils.stringify(first))
    if strong_txt:match("^Table%s+%d+[%.%:]$") then
      local rest = pandoc.List()
      local start_idx = 2
      if start_idx <= #block.content and block.content[start_idx].t == "Space" then
        start_idx = start_idx + 1
      end
      for j = start_idx, #block.content do
        rest:insert(block.content[j])
      end
      return rest
    end
  end
  return nil
end

-- Extract cell plain text and LaTeX from a Pandoc 3.x Table Cell
local function cell_to_inlines(cell)
  local inlines = pandoc.List()
  for bi, b in ipairs(cell.contents) do
    if bi > 1 then
      inlines:insert(pandoc.Space())
    end
    if b.t == "Plain" or b.t == "Para" then
      for _, el in ipairs(b.content) do
        inlines:insert(el)
      end
    end
  end
  return inlines
end

local function cell_has_strong(inlines)
  for _, el in ipairs(inlines) do
    if el.t == "Strong" then
      return true
    end
  end
  return false
end

local function format_header_cell(txt, align)
  local col_spec = (align == "AlignRight") and "r" or ((align == "AlignCenter") and "c" or "l")
  -- Wrap compact two-line headers for numeric columns to keep 7-column table airy
  local line1, line2 = txt:match("^(.-)%s+(%(.*)$")
  if line1 and line2 and line1 ~= "" then
    return "\\begin{tabular}[c]{@{}" .. col_spec .. "@{}}\\textbf{" .. line1 .. "}\\\\\\textbf{" .. line2 .. "}\\end{tabular}"
  end
  if txt == "Sequences won" then
    return "\\begin{tabular}[c]{@{}" .. col_spec .. "@{}}\\textbf{Sequences}\\\\\\textbf{won}\\end{tabular}"
  end
  return "\\textbf{" .. txt .. "}"
end

local function is_group_row(row)
  if #row.cells < 2 then
    return false
  end
  local c1 = trim(pandoc.utils.stringify(row.cells[1]))
  if c1 == "" then
    return false
  end
  for ci = 2, #row.cells do
    if trim(pandoc.utils.stringify(row.cells[ci])) ~= "" then
      return false
    end
  end
  return true
end

local function format_table_latex(tbl, caption_inlines, tab_num)
  local header_rows = tbl.head.rows
  local body_rows = tbl.bodies[1].body
  local ncols = #tbl.colspecs

  local lines = {}
  table.insert(lines, "\\begin{SummaryTable}")
  if caption_inlines then
    local cap_tex = inlines_to_latex(link_refs_in_inlines(caption_inlines))
    table.insert(lines, "\\captionof{table}{" .. cap_tex .. "}\\label{tab:" .. tab_num .. "}")
  else
    table.insert(lines, "\\captionof{table}{Summary results}\\label{tab:" .. tab_num .. "}")
  end

  table.insert(lines, "{\\fontsize{7.5}{8.7}\\selectfont")
  table.insert(lines, "\\renewcommand{\\arraystretch}{1.01}")
  table.insert(lines, "\\setlength{\\tabcolsep}{4.0pt}")

  local spec = {}
  for ci, cs in ipairs(tbl.colspecs) do
    if ci == 1 then
      table.insert(spec, "X")
    elseif cs[1] == "AlignRight" then
      table.insert(spec, "r")
    elseif cs[1] == "AlignCenter" then
      table.insert(spec, "c")
    else
      table.insert(spec, "l")
    end
  end
  table.insert(lines, "\\begin{tabularx}{\\textwidth}{@{}" .. table.concat(spec, " ") .. "@{}}")
  table.insert(lines, "\\toprule")

  -- Header row
  for _, row in ipairs(header_rows) do
    local cells_tex = {}
    for ci, cell in ipairs(row.cells) do
      local txt = inlines_to_latex(cell_to_inlines(cell))
      local align = tbl.colspecs[ci] and tbl.colspecs[ci][1] or "AlignLeft"
      table.insert(cells_tex, format_header_cell(txt, align))
    end
    table.insert(lines, table.concat(cells_tex, " & ") .. " \\\\")
  end
  table.insert(lines, "\\midrule")

  -- Body rows (supports bold full-width group-header sub-rows + shaded headline rows)
  local group_idx = 0
  for _, row in ipairs(body_rows) do
    if is_group_row(row) then
      group_idx = group_idx + 1
      if group_idx > 1 then
        table.insert(lines, "\\midrule")
      end
      local grp_tex = inlines_to_latex(cell_to_inlines(row.cells[1]))
      table.insert(lines, "\\multicolumn{" .. ncols .. "}{@{}l}{\\color{AccentBlue}" .. grp_tex .. "} \\\\")
    else
      local is_highlight = (#row.cells >= 1) and cell_has_strong(cell_to_inlines(row.cells[1]))
      local row_prefix = is_highlight and "\\rowcolor{RowTint}" or ""

      local cells_tex = {}
      for _, cell in ipairs(row.cells) do
        local inl = cell_to_inlines(cell)
        local c_tex = inlines_to_latex(inl)
        -- Use math minus for negative numbers so alignment matches '+'
        c_tex = c_tex:gsub("(%-%d+%.%d+)", "$%1$")
        table.insert(cells_tex, c_tex)
      end
      table.insert(lines, row_prefix .. table.concat(cells_tex, " & ") .. " \\\\")
    end
  end

  table.insert(lines, "\\bottomrule")
  table.insert(lines, "\\end{tabularx}")
  table.insert(lines, "}")
  table.insert(lines, "\\end{SummaryTable}")
  return table.concat(lines, "\n")
end

-- Extract image path from Pandoc 3.x Figure block
local function extract_figure_image_src(fig)
  local src = nil
  pandoc.walk_block(fig, {
    Image = function(img)
      if not src then
        src = img.src
      end
    end
  })
  return src
end

-- Collect all "Author et al." citations across the document
local function collect_citations(doc)
  local text = pandoc.utils.stringify(doc)
  -- Normalize non-breaking spaces (U+00A0) to ASCII spaces
  text = text:gsub("\194\160", " ")
  local seen = {}
  local keys = {}
  for author in text:gmatch("([A-Z][A-Za-z%-]+)%s+et%s+al%.") do
    local low = author:lower()
    local key = KNOWN_REFS[low]
    if not key then
      error("summary_filter.lua: Unknown citation '" .. author .. " et al.' — add it to KNOWN_REFS and references.tex")
    end
    if not seen[key] then
      seen[key] = true
      table.insert(keys, key)
    end
  end
  table.sort(keys)
  return keys
end

function Pandoc(doc)
  local cited_keys = collect_citations(doc)
  local meta = doc.meta
  local blocks = doc.blocks
  local out = pandoc.List()

  local idx = 1
  local n = #blocks

  -- 1. Optional DRAFT blockquote at top
  if idx <= n and blocks[idx].t == "BlockQuote" then
    local bq_txt = trim(pandoc.utils.stringify(blocks[idx]))
    if bq_txt:match("^DRAFT") then
      local inl = pandoc.List()
      if #blocks[idx].content > 0 and blocks[idx].content[1].t == "Para" then
        inl = blocks[idx].content[1].content
      end
      meta.draft_banner = pandoc.MetaInlines(inl)
      idx = idx + 1
    end
  end

  -- 2. Level-1 Title heading
  if idx <= n and blocks[idx].t == "Header" and blocks[idx].level == 1 then
    meta.title = pandoc.MetaInlines(blocks[idx].content)
    idx = idx + 1
  end

  -- 3. Process remaining blocks in single-column reading order (exact Markdown order)
  local fig_num = 0
  local tab_num = 0

  while idx <= n do
    local b = blocks[idx]

    if b.t == "Header" and b.level == 2 then
      -- Section header; never orphan at bottom of a page
      local h_tex = inlines_to_latex(link_refs_in_inlines(b.content))
      out:insert(pandoc.RawBlock("latex", "\\needspace{5\\baselineskip}\n\\section*{" .. h_tex .. "}"))
      idx = idx + 1

    elseif b.t == "Header" and b.level == 3 then
      -- Compact run-in subsection
      local h_tex = inlines_to_latex(link_refs_in_inlines(b.content))
      out:insert(pandoc.RawBlock("latex", "\\subsection*{" .. h_tex .. "}"))
      idx = idx + 1

    elseif b.t == "Figure" then
      fig_num = fig_num + 1
      local src = extract_figure_image_src(b)
      if not src then
        error("summary_filter.lua: Figure " .. fig_num .. " has no image source")
      end
      local cap_inlines = pandoc.List()
      if b.caption and b.caption.long and #b.caption.long > 0 then
        local first_cb = b.caption.long[1]
        if first_cb.t == "Plain" or first_cb.t == "Para" then
          cap_inlines = strip_figure_prefix(first_cb.content)
        end
      end
      local cap_tex = inlines_to_latex(link_refs_in_inlines(cap_inlines))
      local opts = FIG_OPTS[fig_num] or DEFAULT_FIG_OPTS
      local fig_latex = table.concat({
        "\\begin{SummaryFigure}",
        "\\includegraphics[" .. opts .. "]{" .. src .. "}",
        "\\captionof{figure}{" .. cap_tex .. "}\\label{fig:" .. fig_num .. "}",
        "\\end{SummaryFigure}",
      }, "\n")
      out:insert(pandoc.RawBlock("latex", fig_latex))
      idx = idx + 1

    elseif extract_table_caption(b) and idx + 1 <= n and blocks[idx + 1].t == "Table" then
      tab_num = tab_num + 1
      local cap_inlines = extract_table_caption(b)
      local tbl_latex = format_table_latex(blocks[idx + 1], cap_inlines, tab_num)
      out:insert(pandoc.RawBlock("latex", tbl_latex))
      idx = idx + 2

    elseif b.t == "Table" then
      tab_num = tab_num + 1
      local tbl_latex = format_table_latex(b, nil, tab_num)
      out:insert(pandoc.RawBlock("latex", tbl_latex))
      idx = idx + 1

    elseif b.t == "Para" then
      out:insert(pandoc.Para(link_refs_in_inlines(b.content)))
      idx = idx + 1

    else
      out:insert(b)
      idx = idx + 1
    end
  end

  if #cited_keys > 0 then
    meta.cited_refs = pandoc.MetaString(table.concat(cited_keys, ","))
  end

  return pandoc.Pandoc(out, meta)
end
