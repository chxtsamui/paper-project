"""Generate a concise Word report for the agent system design."""

from __future__ import annotations

import zipfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape


OUT = Path("results/comparisons/agent_system_design_report.docx")


AGENT_ROWS = [
    ["RequirementAnalysisAgent", "需求分析", "将自然语言需求转成结构化 JSON，提取功能点、输入输出、约束、边界情况和可测试点。"],
    ["DevelopmentStrategyAgent", "方案规划", "生成多个开发方案，并基于覆盖率、简单性、可测试性、风险等因素计算初始分。"],
    ["CodeGenerationAgent", "代码生成/修复", "根据选中方案生成代码和测试；repair 模式下根据错误日志修复；仓库模式下生成相对路径文件。"],
    ["ExecutorAgent", "执行与测试", "在临时目录写入文件，执行 py_compile 和 pytest；仓库模式下先复制仓库再修改，避免污染原仓库。"],
    ["ErrorAnalyzerAgent", "错误分析与路由", "判断错误类型，并决定 success、repair、switch_plan 或 retrieve_more_context。"],
    ["FailureMemory", "失败记忆", "记录失败方案、架构、目标文件、错误类型和 penalty，后续评分时对相似失败方案降权。"],
    ["RepoContextAgent", "仓库上下文分析", "扫描仓库结构，用 AST 提取函数、类、import，识别相关文件、测试文件和可复用代码。"],
]

INNOVATION_ROWS = [
    ["错误感知路由", "根据错误类型选择修复当前代码、切换方案或重新获取仓库上下文。"],
    ["多方案生成与评分", "同一需求先生成多个方案，再用明确评分公式排序，降低一次性生成的偶然性。"],
    ["Failure Memory", "把历史失败经验写入 JSON，在后续方案评分中降低相似失败方案优先级。"],
    ["仓库级上下文", "通过 RepoContextAgent 支持已有仓库的相关文件选择、函数复用和测试补充。"],
    ["无复杂框架", "不使用 LangGraph/LangChain，使用普通 Python Pipeline，流程透明、易调试、易做消融实验。"],
    ["可对比实验", "提供 Direct、MultiPlan、Ours 三组脚本，用于验证多方案、错误分析和修复机制的贡献。"],
]

BASELINE_ROWS = [
    ["Direct", "CodeGenerationAgent + ExecutorAgent", "最快，但没有需求分析、多方案、修复和切换。"],
    ["MultiPlan", "需求分析 + 多方案 + 执行", "能换方案，但不分析错误，不 repair，不写 Failure Memory。"],
    ["Ours", "全部智能体 + 失败记忆", "能根据错误类型决定修复当前代码或切换方案。"],
]

MODE_ROWS = [
    ["从零生成模式", "自然语言需求", "main.py + test_main.py", "适合小型软件需求和自建数据集。"],
    ["仓库级模式", "自然语言需求 + repo_path", "相对仓库路径的完整文件内容", "适合在已有项目中增加功能或修改代码。"],
]


def paragraph(text: str = "", bold: bool = False, size: str | None = None) -> str:
    props = ['<w:rFonts w:ascii="Microsoft YaHei" w:hAnsi="Microsoft YaHei" w:eastAsia="Microsoft YaHei"/>']
    if bold:
        props.append("<w:b/>")
    if size:
        props.append(f'<w:sz w:val="{size}"/>')
    return (
        "<w:p><w:r><w:rPr>"
        + "".join(props)
        + '</w:rPr><w:t xml:space="preserve">'
        + escape(str(text))
        + "</w:t></w:r></w:p>"
    )


def heading(text: str, level: int = 1) -> str:
    return paragraph(text, bold=True, size="32" if level == 1 else "26")


def cell(text: str, bold: bool = False) -> str:
    return '<w:tc><w:tcPr><w:tcW w:w="3200" w:type="dxa"/></w:tcPr>' + paragraph(text, bold=bold) + "</w:tc>"


def table(headers: list[str], rows: list[list[str]]) -> str:
    xml = [
        '<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/>'
        '<w:tblBorders><w:top w:val="single" w:sz="4"/>'
        '<w:left w:val="single" w:sz="4"/>'
        '<w:bottom w:val="single" w:sz="4"/>'
        '<w:right w:val="single" w:sz="4"/>'
        '<w:insideH w:val="single" w:sz="4"/>'
        '<w:insideV w:val="single" w:sz="4"/></w:tblBorders></w:tblPr>'
    ]
    xml.append("<w:tr>" + "".join(cell(item, True) for item in headers) + "</w:tr>")
    for row in rows:
        xml.append("<w:tr>" + "".join(cell(item) for item in row) + "</w:tr>")
    xml.append("</w:tbl>")
    return "".join(xml)


def build_document_xml() -> str:
    body = [
        heading("多智能体代码生成系统设计报告", 1),
        paragraph("生成时间：" + datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        heading("一、项目概述", 2),
        paragraph("本项目是一个基于需求分析与错误感知路由的多智能体代码生成系统。系统不使用 LangGraph 或 LangChain，而是用普通 Python Pipeline 串联多个专职 Agent。"),
        paragraph("系统既支持从零生成 main.py/test_main.py，也支持在给定已有仓库路径时进行仓库级上下文分析和代码修改。"),
        heading("二、各智能体职责", 2),
        table(["Agent/模块", "定位", "主要职责"], AGENT_ROWS),
        heading("三、协作流程", 2),
        paragraph("Requirement -> RequirementAnalysisAgent -> DevelopmentStrategyAgent -> CodeGenerationAgent -> ExecutorAgent -> ErrorAnalyzerAgent -> Repair / Switch Plan -> FailureMemory"),
        paragraph("仓库级模式会在需求分析后增加 RepoContextAgent，用于扫描仓库、选择相关文件、推荐复用代码和修改位置。"),
        heading("四、核心创新点", 2),
        table(["创新点", "说明"], INNOVATION_ROWS),
        heading("五、两种运行模式", 2),
        table(["模式", "输入", "输出", "特点"], MODE_ROWS),
        heading("六、与 Baseline 的区别", 2),
        table(["方法", "使用的能力", "差异"], BASELINE_ROWS),
        heading("七、总结", 2),
        paragraph("该系统的核心价值在于：把代码生成从一次性输出扩展为可观测、可路由、可修复的工程流程。通过多方案评分、错误感知路由和失败记忆，系统能在失败后选择更合理的下一步，而不是简单重试。"),
    ]
    section = '<w:sectPr><w:pgSz w:w="16838" w:h="11906" w:orient="landscape"/><w:pgMar w:top="720" w:right="720" w:bottom="720" w:left="720"/></w:sectPr>'
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        + "".join(body)
        + section
        + "</w:body></w:document>"
    )


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""
    styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Microsoft YaHei" w:hAnsi="Microsoft YaHei" w:eastAsia="Microsoft YaHei"/></w:rPr></w:rPrDefault></w:docDefaults>
<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:tblPr><w:tblBorders><w:top w:val="single" w:sz="4"/><w:left w:val="single" w:sz="4"/><w:bottom w:val="single" w:sz="4"/><w:right w:val="single" w:sz="4"/><w:insideH w:val="single" w:sz="4"/><w:insideV w:val="single" w:sz="4"/></w:tblBorders></w:tblPr></w:style>
</w:styles>"""
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types.encode("utf-8"))
        archive.writestr("_rels/.rels", rels.encode("utf-8"))
        archive.writestr("word/document.xml", build_document_xml().encode("utf-8"))
        archive.writestr("word/styles.xml", styles.encode("utf-8"))
    print(OUT.resolve())


if __name__ == "__main__":
    main()
