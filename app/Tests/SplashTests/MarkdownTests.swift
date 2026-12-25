import AppKit
import Testing
import WebKit

@testable import Splash

/// How the transcript's page draws Markdown (markdown.js, markdown.css).
extension TranscriptTests {
    func drawn<Value>(_ script: String, as type: Value.Type = [Int].self) async throws -> Value? {
        let (_, webView, window) = try await shownPage()
        defer { window.orderOut(nil) }
        return try await webView.callAsyncJavaScript(script, contentWorld: .page) as? Value
    }

    /// The page's Content-Security-Policy refuses markdown-it's inline `text-align`; markdown.js uses a class.
    @Test func aTablesAlignedColumnsShowAligned() async throws {
        let aligns = try await drawn("""
            const box = document.createElement('div')
            document.body.append(box)
            markdown.draw(box, '| Model | Memory | Speed | Notes |\\n|:------|-------:|:-----:|-------|\\n| Small | 16 GB | 95 tok/s | quick |')
            const aligns = [...box.querySelectorAll('td')].map(c => getComputedStyle(c).textAlign).join(',')
            box.remove()
            return aligns
            """, as: String.self)
        #expect(aligns == "left,right,center,left")
    }

    @Test func aBareAddressIsALink() async throws {
        let links = try await drawn("""
            const box = document.createElement('div')
            markdown.draw(box, 'See https://example.org/a?b=1. Or ftp://example.org/f, a@example.org, `https://in.code/`.')
            return [...box.querySelectorAll('a')].map(link => link.getAttribute('href')).join(' ')
            """, as: String.self)
        #expect(links == "https://example.org/a?b=1 mailto:a@example.org")
    }

    /// CommonMark keeps asterisks between full-width punctuation and a Chinese character as text.
    @Test func boldBesideChineseTextShowsBold() async throws {
        let shown = try await drawn("""
            const box = document.createElement('div')
            markdown.draw(box, '信号量允许**指定数量（N）**的线程同时访问，而**“互斥锁”**只允许一个。\\n\\nA **bold** word, 2 * 3 * 4, and **（括号）**开头。')
            return [[...box.querySelectorAll('strong')].map(e => e.textContent).join('|'), box.textContent]
            """, as: [String].self)
        #expect(shown?.first == "指定数量（N）|“互斥锁”|bold|（括号）")
        #expect(shown?.last.map { !$0.contains("**") && $0.contains("2 * 3 * 4") } == true, "\(shown ?? [])")
    }

    @Test func aTablesColumnIsNeverNarrowerThanItsLongestWord() async throws {
        let heights = try await drawn("""
            const box = document.createElement('div')
            // As narrow as the chat's column at the window's least size, where the two wide
            // columns take the room (the property, as the page's policy refuses a style attribute).
            box.style.width = '520px'
            document.body.append(box)
            const wide = "Annotations are evaluated lazily, which speeds a module's import. ".repeat(3)
            markdown.draw(box, `| Feature | Python 3.14 | Python 3.15 |\\n|---|---|---|\\n| 1 | ${wide} | ${wide} |\\n| 2 | ${wide} | ${wide} |`)
            const heights = [box.querySelector('th > div').getBoundingClientRect().height,
                             box.querySelector('td > div').getBoundingClientRect().height]
            box.remove()
            return heights
            """, as: [Double].self) ?? []
        #expect(heights.count == 2 && heights[0] > 0 && heights[0] == heights[1], "\(heights)")
    }

    /// The header line waits until it is a table, or until the reply ends.
    @Test func aTableThatStreamsNeverShowsItsBars() async throws {
        let counts = try await drawn("""
            const box = document.createElement('div')
            // Of each text as it streams: how many tables it draws, whether a bar shows, and how
            // many blocks; then the last text, whole.
            const stream = (text, live = true) => {
              markdown.draw(box, text, live)
              return [box.querySelectorAll('table').length, box.textContent.includes('|') ? 1 : 0, box.children.length]
            }
            const texts = ['Here they are:\\n\\n| File | Si', 'Here they are:\\n\\n| File | Size |\\n',
                           'Here they are:\\n\\n| File | Size |\\n|--', 'Here they are:\\n| File | Size |\\n|:--|',
                           'Here they are:\\n\\n| File | Size |\\n|---|---|\\n| a.py | 1 K',
                           'Then:\\n\\n|x| is its size']
            return [...texts.flatMap(text => stream(text)), ...stream(texts[5], false)]
            """) ?? []
        #expect(Array(counts.prefix(9)) == [0, 0, 1, 0, 0, 1, 0, 0, 1], "\(counts)")
        // Under a sentence with no empty line between.
        #expect(Array(counts.dropFirst(9).prefix(3)) == [0, 0, 1], "\(counts)")
        #expect(Array(counts.dropFirst(12).prefix(3)) == [1, 0, 2], "\(counts)")
        // A line of bars that is no table.
        #expect(Array(counts.dropFirst(15)) == [0, 0, 1, 0, 1, 2], "\(counts)")
    }

    /// \( \), \[ \] and $$ $$ keep their backslashes, and * and _ within are no emphasis; prices stay text.
    @Test func mathShowsAsTheModelWroteIt() async throws {
        let checks = try await drawn(#"""
            const box = document.createElement('div')
            const same = (selector, text) => [...box.querySelectorAll(selector)].map(element => element.textContent)
              .join('|') === text ? 1 : 0
            markdown.draw(box, 'So \\(a*b*c_d_e\\) and $$x_1 * y_1$$, for $5 and $10.\n\n\\[\n\\sum_i x_i * y_i\n\\]')
            const whole = [same('code.math', '\\(a*b*c_d_e\\)|$$x_1 * y_1$$'), same('pre.math', '\\[\n\\sum_i x_i * y_i\n\\]'),
                           box.querySelectorAll('em').length, box.textContent.includes('for $5 and $10.') ? 1 : 0]
            const frames = ['Then:\n\n$$', 'Then:\n\n$$\n\\frac{a*b}{c', 'Then:\n\n$$\n\\frac{a*b}{c}\n$$'].map(text => {
              markdown.draw(box, text, true)
              return same('pre.math', text.slice('Then:\n\n'.length)) + box.querySelectorAll('em').length * 10
            })
            markdown.draw(box, '$$ is the shell process ID.\n\nAnother *paragraph*.')
            const prose = [box.querySelectorAll('pre.math').length, box.querySelectorAll('em').length]
            markdown.draw(box, "Joe's ($$) and Luigi's ($$$)")
            const tiers = [box.querySelectorAll('.math').length, box.textContent.includes("Joe's ($$) and Luigi's ($$$)") ? 1 : 0]
            return [...whole, ...frames, ...prose, ...tiers]
            """#) ?? []
        #expect(checks == [1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1], "\(checks)")
    }

    /// Searching from every open mark would be quadratic in the reply's length on every frame.
    @Test func openMarksThatNeverCloseAreSearchedOnce() async throws {
        let searches = try await drawn(#"""
            let searches = 0
            const methods = ['indexOf', 'lastIndexOf'].map(name => [name, String.prototype[name]])
            for (const [name, method] of methods) {
              String.prototype[name] = function (search, ...rest) {
                if (['\\)', '\\]', '$$'].includes(search)) searches += 1
                return method.call(this, search, ...rest)
              }
            }
            try {
              markdown.draw(document.createElement('div'), `x ${'\\( '.repeat(2000)}\n\ny ${'a\\[b '.repeat(2000)}`)
            } finally {
              for (const [name, method] of methods) String.prototype[name] = method
            }
            return searches
            """#, as: Int.self)
        #expect(searches == 2)
    }

    @Test func aCopiedCheckStaysAsTheReplyStreams() async throws {
        let checks = try await drawn("""
            const box = document.createElement('div')
            document.body.append(box)
            markdown.draw(box, 'Run:\\n\\n```sh\\nmake', true)
            const button = box.querySelector('.copy-code')
            // As its click does (transcript.js).
            page.copy(button, 'make')
            markdown.draw(box, 'Run:\\n\\n```sh\\nmake test', true)
            markdown.draw(box, 'Run:\\n\\n```sh\\nmake test\\n```', true)
            markdown.draw(box, 'Run:\\n\\n```sh\\nmake test\\n```', false)
            const kept = box.querySelector('.copy-code')
            box.remove()
            return [kept === button ? 1 : 0, kept.classList.contains('copied') ? 1 : 0]
            """) ?? []
        #expect(checks == [1, 1], "\(checks)")
    }
}
