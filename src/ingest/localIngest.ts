import { Unzip, UnzipInflate } from 'fflate';

import type { StudyCollection } from '../core/types';
import {
  assembleVolumesFromBuffers,
  isIgnoredFileName,
  isLikelyDicomFile,
  type DicomBufferInput,
  type IngestProgressCallback,
} from './dicomParser';

const ZIP_EXTENSION = /\.zip$/i;

function isZipName(name: string): boolean {
  return ZIP_EXTENSION.test(name);
}

/**
 * Streaming ZIP extraction with fflate. Only candidate DICOM entries are
 * retained; AppleDouble, `.DS_Store`, DICOMDIR, reports, and executables are
 * released immediately.
 */
export async function extractZipBuffers(
  data: Uint8Array,
  onProgress?: IngestProgressCallback,
): Promise<DicomBufferInput[]> {
  const output: DicomBufferInput[] = [];

  await new Promise<void>((resolve, reject) => {
    const unzipper = new Unzip();
    unzipper.register(UnzipInflate);

    let pending = 0;
    let pushDone = false;
    let settled = false;

    const finish = () => {
      if (!settled && pushDone && pending === 0) {
        settled = true;
        resolve();
      }
    };

    unzipper.onfile = (file) => {
      if (isIgnoredFileName(file.name) || file.name.endsWith('/')) {
        file.terminate();
        return;
      }

      pending++;
      const chunks: Uint8Array[] = [];
      let total = 0;
      let completed = false;

      file.ondata = (error, chunk, final) => {
        if (completed) return;
        if (error) {
          completed = true;
          pending--;
          finish();
          return;
        }
        if (chunk && chunk.length) {
          chunks.push(chunk.slice());
          total += chunk.length;
        }
        if (final) {
          completed = true;
          const merged = new Uint8Array(total);
          let offset = 0;
          for (const part of chunks) {
            merged.set(part, offset);
            offset += part.length;
          }
          if (isLikelyDicomFile(merged, file.name)) {
            output.push({ fileName: file.name, data: merged });
            onProgress?.({
              phase: 'Extracting ZIP archive',
              processed: output.length,
              total: 0,
              fileName: file.name,
            });
          }
          pending--;
          finish();
        }
      };
      file.start();
    };

    try {
      unzipper.push(data, true);
      pushDone = true;
      finish();
    } catch (error) {
      if (!settled) {
        settled = true;
        reject(error);
      }
    }
  });

  return output;
}

async function fileToBuffer(file: File): Promise<DicomBufferInput | null> {
  if (isIgnoredFileName(file.name) && !isZipName(file.name)) return null;
  const data = await file.arrayBuffer();
  if (isZipName(file.name)) return null;
  return { fileName: file.name, data };
}

async function ingestFiles(files: File[], onProgress?: IngestProgressCallback): Promise<StudyCollection> {
  const buffers: DicomBufferInput[] = [];
  const total = files.length;

  for (let index = 0; index < files.length; index++) {
    const file = files[index];
    onProgress?.({
      phase: 'Reading local files',
      processed: index,
      total,
      fileName: file.name,
    });

    if (isZipName(file.name)) {
      try {
        const zipBytes = new Uint8Array(await file.arrayBuffer());
        const extracted = await extractZipBuffers(zipBytes, (p) =>
          onProgress?.({
            ...p,
            processed: index,
            total,
            fileName: `${file.name}/${p.fileName ?? ''}`,
          }),
        );
        buffers.push(...extracted);
      } catch {
        // Ignore corrupt ZIPs and continue with the rest of the folder.
      }
      continue;
    }

    const buffer = await fileToBuffer(file);
    if (buffer) buffers.push(buffer);
  }

  onProgress?.({
    phase: 'Assembling volumes',
    processed: total,
    total,
  });
  return assembleVolumesFromBuffers(buffers, onProgress);
}

/** Ingest a flat list of browser File objects (including `.zip` archives). */
export async function ingestFileList(
  files: File[] | FileList,
  onProgress?: IngestProgressCallback,
): Promise<StudyCollection> {
  const list = Array.from(files as ArrayLike<File>);
  return ingestFiles(list, onProgress);
}

/* -------------------------------------------------------------------------- */
/* Drag & drop with recursive directory traversal                             */
/* -------------------------------------------------------------------------- */

function entryFile(entry: FileSystemFileEntry): Promise<File> {
  return new Promise((resolve, reject) => entry.file(resolve, reject));
}

async function readDirectoryEntries(
  reader: FileSystemDirectoryReader,
): Promise<FileSystemEntry[]> {
  const all: FileSystemEntry[] = [];
  for (;;) {
    const batch = await new Promise<FileSystemEntry[]>((resolve, reject) =>
      reader.readEntries(resolve, reject),
    );
    if (!batch.length) break;
    all.push(...batch);
  }
  return all;
}

async function collectEntryFiles(entry: FileSystemEntry, files: File[]): Promise<void> {
  if (entry.isFile) {
    try {
      files.push(await entryFile(entry as FileSystemFileEntry));
    } catch {
      // Ignore unreadable files.
    }
    return;
  }
  if (entry.isDirectory) {
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    const children = await readDirectoryEntries(reader);
    for (const child of children) {
      await collectEntryFiles(child, files);
    }
  }
}

/**
 * Ingest a native drag-and-drop payload. Supports recursive directory traversal
 * through `webkitGetAsEntry()` and ZIP archives dropped alongside DICOM files.
 */
export async function ingestDroppedItems(
  items: DataTransferItemList,
  onProgress?: IngestProgressCallback,
): Promise<StudyCollection> {
  const files: File[] = [];

  for (let index = 0; index < items.length; index++) {
    const item = items[index];
    if (item.kind !== 'file') continue;

    const entry = item.webkitGetAsEntry?.();
    if (entry) {
      await collectEntryFiles(entry, files);
    } else {
      const file = item.getAsFile();
      if (file) files.push(file);
    }
    onProgress?.({
      phase: 'Scanning dropped items',
      processed: index + 1,
      total: items.length,
      fileName: entry?.name,
    });
  }

  return ingestFiles(files, onProgress);
}

/* -------------------------------------------------------------------------- */
/* Native directory picker with webkitdirectory fallback                      */
/* -------------------------------------------------------------------------- */

async function collectDirectoryHandleFiles(
  directory: FileSystemDirectoryHandle,
  files: File[],
): Promise<void> {
  const anyDirectory = directory as unknown as {
    values?: () => AsyncIterable<FileSystemHandle>;
    entries?: () => AsyncIterable<[string, FileSystemHandle]>;
  };

  if (typeof anyDirectory.values === 'function') {
    for await (const handle of anyDirectory.values()) {
      if (handle.kind === 'file') {
        try {
          files.push(await (handle as FileSystemFileHandle).getFile());
        } catch {
          // Ignore permission / race errors.
        }
      } else if (handle.kind === 'directory') {
        await collectDirectoryHandleFiles(handle as FileSystemDirectoryHandle, files);
      }
    }
    return;
  }

  if (typeof anyDirectory.entries === 'function') {
    for await (const [, handle] of anyDirectory.entries()) {
      if (handle.kind === 'file') {
        try {
          files.push(await (handle as FileSystemFileHandle).getFile());
        } catch {
          // Ignore permission / race errors.
        }
      } else if (handle.kind === 'directory') {
        await collectDirectoryHandleFiles(handle as FileSystemDirectoryHandle, files);
      }
    }
  }
}

function pickDirectoryWithInput(onProgress?: IngestProgressCallback): Promise<StudyCollection> {
  return new Promise((resolve, reject) => {
    if (typeof document === 'undefined') {
      reject(new Error('No directory picker available in this environment'));
      return;
    }
    const input = document.createElement('input');
    input.type = 'file';
    input.multiple = true;
    (input as HTMLInputElement & { webkitdirectory: boolean }).webkitdirectory = true;
    input.style.display = 'none';
    input.onchange = () => {
      const files = input.files ? Array.from(input.files) : [];
      input.remove();
      void ingestFileList(files, onProgress).then(resolve, reject);
    };
    document.body.appendChild(input);
    input.click();
  });
}

/**
 * Open a local folder using the File System Access API when available, with a
 * graceful `<input webkitdirectory>` fallback for Safari/Firefox.
 */
export async function openLocalDirectory(
  onProgress?: IngestProgressCallback,
): Promise<StudyCollection> {
  if (typeof window === 'undefined') {
    return pickDirectoryWithInput(onProgress);
  }
  const picker = (window as unknown as {
    showDirectoryPicker?: () => Promise<FileSystemDirectoryHandle>;
  }).showDirectoryPicker;

  if (typeof picker === 'function') {
    try {
      const directory = await picker();
      const files: File[] = [];
      await collectDirectoryHandleFiles(directory, files);
      return ingestFiles(files, onProgress);
    } catch (error) {
      // AbortError means the user cancelled; fall through only for missing API.
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw error;
      }
    }
  }

  return pickDirectoryWithInput(onProgress);
}
