;;; export.el --- Export orgmode docs to RST for Sphinx -*- lexical-binding: t -*-

;; Usage: emacs --batch -l docs/export.el
;; Aligns with rsx-rs radsex-export-all recursive style for maintainability;
;; keeps recursive export and ox-rst. See rgpycrumbs/docs/export.el for pandoc
;; pre-pass variant.

;; Install ox-rst from MELPA if not already available
(require 'package)
(add-to-list 'package-archives '("melpa" . "https://melpa.org/packages/") t)
(package-initialize)
(unless (package-installed-p 'ox-rst)
  (package-refresh-contents)
  (package-install 'ox-rst))

(setq user-full-name "anneal developers")
(require 'org)
;; ox-rst 20250428 is byte-compiled against Org's inlined
;; `org-element-property'. For a standard property such as `:value`
;; that inline expands to `org-element-property-raw' and never resolves
;; an `org-element-deferred' value. `string-match' then receives the
;; deferred vector. Loading the source, with native compilation off,
;; keeps the calls as function calls, and `org-element--property'
;; resolves them.
(setq inhibit-automatic-native-compilation t)
(require 'ox-rst)

(defun anneal-manual-link (text backend _info)
  "Keep links between Org chapters on the published HTML pages."
  (if (eq backend 'rst)
      (replace-regexp-in-string
       "<\\([[:alnum:]_./-]+\\)\\.rst\\(#[^>]+\\)?>" "<\\1.html\\2>" text)
    text))

(add-to-list 'org-export-filter-link-functions #'anneal-manual-link)
(load (locate-library "ox-rst.el") nil nil t)

(defun radsex-changelog-body (org-dir)
  "Write the reStructuredText form of CHANGELOG.md beside the page.
An `export markdown' include is dropped by ox-rst, and an Org
conversion of the same file turns the towncrier marker into an
unknown directive. The page includes this file as an RST export
block, which ox-rst copies through."
  (let ((markdown (expand-file-name "../../CHANGELOG.md" org-dir))
        (body (expand-file-name ".changelog-body.rst" org-dir)))
    (unless (zerop (call-process "pandoc" nil nil nil
                                 "-f" "markdown+tex_math_single_backslash"
                                 "-t" "rst" markdown "-o" body))
      (error "pandoc could not convert %s" markdown))
    ;; The changelog lives at the root of the manual. Link to the exported
    ;; chapter and let Sphinx verify the target for each output format.
    (with-temp-buffer
      (insert-file-contents body)
      (goto-char (point-min))
      (while (re-search-forward "`docs/source/\\([[:alnum:]_./-]+\\) <docs/source/\\1\\.rst>`__?" nil t)
        (replace-match ":doc:`/\\1`" t))
      (write-region (point-min) (point-max) body nil 'silent))))

(defun radsex-export-all ()
  "Export all orgmode files under docs/orgmode/ to RST under docs/source/.
Recursive by construction (directory-files-recursively). Matches the
Diataxis layout (index, quickstart, tutorials/*, howto/*, explanation/*,
reference/*, dev/*) and preserves existing publish :recursive t behaviour
while providing explicit per-file messages."
  (let* ((script-dir (file-name-directory (or load-file-name buffer-file-name)))
         (org-dir (expand-file-name "orgmode" script-dir))
         (rst-dir (expand-file-name "source" script-dir)))
    (radsex-changelog-body org-dir)
    (dolist (rst-file (directory-files-recursively rst-dir "\\.rst$"))
      (delete-file rst-file))
    (dolist (org-file (directory-files-recursively org-dir "\\.org$"))
      (unless (string-prefix-p "." (file-name-nondirectory org-file))
        (let* ((relative (file-relative-name org-file org-dir))
               (rst-file (expand-file-name
                          (concat (file-name-sans-extension relative) ".rst")
                          rst-dir))
               (rst-parent (file-name-directory rst-file)))
          (unless (file-directory-p rst-parent)
            (make-directory rst-parent t))
          (with-current-buffer (find-file-noselect org-file)
            (org-export-to-file 'rst rst-file nil nil nil nil)
            (kill-buffer))
          (message "Exported %s -> %s" org-file rst-file))))))
(radsex-export-all)

;; A standalone error page keeps its links and styles at any request depth.
(require 'ox-html)
(let* ((root (file-name-directory load-file-name))
       (target (expand-file-name "source/404.html" root)))
  (with-current-buffer (find-file-noselect (expand-file-name "404.org" root))
    (org-export-to-file 'html target nil nil nil nil)
    (kill-buffer)))
