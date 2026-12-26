/**
 * 文档分块数据结构：
 * 相比教学原型新增了 section / startLine / endLine 溯源元数据，
 * 供 rag_search 输出精确引用标签 [source#section:L10-L35]（Grounded Citations）。
 */
export interface Chunk {
  id: string;
  text: string;
  source: string;
  index: number;
  tokenEstimate: number;
  /** 当前片段所属的最近一级 Markdown 标题 */
  section?: string;
  /** 片段在原文档中的起始行号（1-indexed） */
  startLine?: number;
  /** 片段在原文档中的结束行号（1-indexed） */
  endLine?: number;
}

const TARGET_TOKENS = 256;
const CHARS_PER_TOKEN = 4;
const TARGET_CHARS = TARGET_TOKENS * CHARS_PER_TOKEN;

interface ParagraphBlock {
  text: string;
  startLine: number;
  endLine: number;
  heading?: string;
}

/**
 * 将原始文本按空行拆分为带精确起止行号的段落块。
 * 保留原始行号映射，确保后续按长度合并或长段切句时仍能追溯到原文件行区间。
 */
function parseParagraphBlocks(text: string): ParagraphBlock[] {
  const lines = text.split('\n');
  const blocks: ParagraphBlock[] = [];

  let buf: string[] = [];
  let blockStart = 1;

  const flush = (endLine: number) => {
    const joined = buf.join('\n').trim();
    if (joined) {
      const headingMatch = joined.match(/^#{1,3}\s+(.+)/);
      blocks.push({
        text: joined,
        startLine: blockStart,
        endLine,
        heading: headingMatch ? headingMatch[1].trim() : undefined,
      });
    }
    buf = [];
  };

  for (let i = 0; i < lines.length; i++) {
    const lineNo = i + 1;
    if (lines[i].trim() === '') {
      if (buf.length > 0) flush(lineNo - 1);
    } else {
      if (buf.length === 0) blockStart = lineNo;
      buf.push(lines[i]);
    }
  }
  if (buf.length > 0) flush(lines.length);

  return blocks;
}

/**
 * 按段落边界与 Markdown 标题切分文档：
 * 1. 遇到新标题时在当前 chunk 已有足够内容的情况下主动切分，保持语义完整；
 * 2. 单个超长段落按中英文句末标点切分，避免撑爆 Embedding 窗口；
 * 3. 全程维护 section / startLine / endLine 供引用溯源使用。
 */
export function chunkDocument(source: string, text: string): Chunk[] {
  const blocks = parseParagraphBlocks(text);
  const chunks: Chunk[] = [];

  let current = '';
  let currentSection: string | undefined;
  let chunkSection: string | undefined;
  let chunkStartLine: number | undefined;
  let chunkEndLine: number | undefined;
  let idx = 0;

  const emitCurrent = () => {
    const trimmed = current.trim();
    if (!trimmed) return;
    chunks.push(
      makeChunk(source, trimmed, idx++, chunkSection, chunkStartLine, chunkEndLine),
    );
    current = '';
    chunkStartLine = undefined;
    chunkEndLine = undefined;
    chunkSection = currentSection;
  };

  for (const block of blocks) {
    const trimmed = block.text;
    const isHeading = Boolean(block.heading);

    if ((isHeading && current.length > 50) || (current.length + trimmed.length + 2 > TARGET_CHARS && current.length > 0)) {
      emitCurrent();
    }

    if (block.heading) {
      currentSection = block.heading;
      if (current.length === 0) {
        chunkSection = currentSection;
      }
    }

    if (trimmed.length > TARGET_CHARS) {
      if (current.length > 0) {
        emitCurrent();
      }
      const sentences = trimmed.split(/(?<=[。！？.!?])\s*/);
      let sentBuf = '';
      for (const sent of sentences) {
        if (!sent) continue;
        if (sentBuf.length + sent.length + 1 > TARGET_CHARS && sentBuf.length > 0) {
          chunks.push(
            makeChunk(source, sentBuf.trim(), idx++, currentSection, block.startLine, block.endLine),
          );
          sentBuf = '';
        }
        sentBuf += (sentBuf ? ' ' : '') + sent;
      }
      if (sentBuf.trim()) {
        current = sentBuf.trim();
        chunkSection = currentSection;
        chunkStartLine = block.startLine;
        chunkEndLine = block.endLine;
      }
    } else {
      if (chunkStartLine === undefined) {
        chunkStartLine = block.startLine;
        chunkSection = currentSection;
      }
      chunkEndLine = block.endLine;
      current += (current ? '\n\n' : '') + trimmed;
    }
  }

  emitCurrent();
  return chunks;
}

function makeChunk(
  source: string,
  text: string,
  index: number,
  section?: string,
  startLine?: number,
  endLine?: number,
): Chunk {
  return {
    id: `${source}#${index}`,
    text,
    source,
    index,
    tokenEstimate: Math.ceil(text.length / CHARS_PER_TOKEN),
    section,
    startLine,
    endLine,
  };
}

/**
 * 格式化标准化引用标签，例如：docs/guide.md#快速开始:L12-L28
 */
export function formatChunkCitation(chunk: Pick<Chunk, 'source' | 'section' | 'startLine' | 'endLine'>): string {
  const sec = chunk.section ? `#${chunk.section}` : '';
  const lines =
    chunk.startLine !== undefined && chunk.endLine !== undefined
      ? `:L${chunk.startLine}-L${chunk.endLine}`
      : '';
  return `${chunk.source}${sec}${lines}`;
}
