#!/usr/bin/env python3
"""
Script to generate code documentation from docstrings.
Extracts docstrings from Python modules and creates formatted documentation.
"""

import ast
import os
import sys
from pathlib import Path
from typing import Dict, List, Any
import argparse


class DocstringExtractor(ast.NodeVisitor):
    """Extract docstrings from Python AST."""
    
    def __init__(self):
        self.docs = {
            'classes': {},
            'functions': {},
            'module_doc': None
        }
        self.current_class = None
    
    def visit_Module(self, node):
        """Extract module-level docstring."""
        if (ast.get_docstring(node)):
            self.docs['module_doc'] = ast.get_docstring(node)
        self.generic_visit(node)
    
    def visit_ClassDef(self, node):
        """Extract class docstrings and methods."""
        self.current_class = node.name
        class_doc = ast.get_docstring(node)
        
        self.docs['classes'][node.name] = {
            'docstring': class_doc,
            'methods': {},
            'line_number': node.lineno
        }
        
        # Visit class methods
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                method_doc = ast.get_docstring(item)
                self.docs['classes'][node.name]['methods'][item.name] = {
                    'docstring': method_doc,
                    'line_number': item.lineno,
                    'args': [arg.arg for arg in item.args.args]
                }
        
        self.current_class = None
    
    def visit_FunctionDef(self, node):
        """Extract function docstrings."""
        if self.current_class is None:  # Only top-level functions
            func_doc = ast.get_docstring(node)
            self.docs['functions'][node.name] = {
                'docstring': func_doc,
                'line_number': node.lineno,
                'args': [arg.arg for arg in node.args.args]
            }


def extract_docstrings(file_path: Path) -> Dict[str, Any]:
    """Extract docstrings from a Python file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        tree = ast.parse(content)
        extractor = DocstringExtractor()
        extractor.visit(tree)
        
        return extractor.docs
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return {'classes': {}, 'functions': {}, 'module_doc': None}


def format_markdown_docs(module_name: str, docs: Dict[str, Any]) -> str:
    """Format extracted docstrings as Markdown."""
    md_content = []
    
    # Module header
    md_content.append(f"# {module_name}\n")
    
    # Module docstring
    if docs['module_doc']:
        md_content.append(f"{docs['module_doc']}\n")
    
    # Classes
    if docs['classes']:
        md_content.append("## Classes\n")
        
        for class_name, class_info in docs['classes'].items():
            md_content.append(f"### {class_name}\n")
            
            if class_info['docstring']:
                md_content.append(f"{class_info['docstring']}\n")
            
            # Methods
            if class_info['methods']:
                md_content.append("#### Methods\n")
                
                for method_name, method_info in class_info['methods'].items():
                    md_content.append(f"##### {method_name}\n")
                    
                    # Method signature
                    args_str = ', '.join(method_info['args'])
                    md_content.append(f"```python\n{method_name}({args_str})\n```\n")
                    
                    if method_info['docstring']:
                        md_content.append(f"{method_info['docstring']}\n")
    
    # Functions
    if docs['functions']:
        md_content.append("## Functions\n")
        
        for func_name, func_info in docs['functions'].items():
            md_content.append(f"### {func_name}\n")
            
            # Function signature
            args_str = ', '.join(func_info['args'])
            md_content.append(f"```python\n{func_name}({args_str})\n```\n")
            
            if func_info['docstring']:
                md_content.append(f"{func_info['docstring']}\n")
    
    return '\n'.join(md_content)


def generate_module_docs(src_dir: Path, output_dir: Path):
    """Generate documentation for all Python modules in src directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all Python files
    python_files = list(src_dir.rglob("*.py"))
    
    for py_file in python_files:
        if py_file.name == '__init__.py':
            continue
        
        # Get relative module path
        rel_path = py_file.relative_to(src_dir)
        module_name = str(rel_path).replace('/', '.').replace('.py', '')
        
        print(f"Processing {module_name}...")
        
        # Extract docstrings
        docs = extract_docstrings(py_file)
        
        # Generate markdown
        md_content = format_markdown_docs(module_name, docs)
        
        # Save documentation
        output_file = output_dir / f"{module_name.replace('.', '_')}.md"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(md_content)
        
        print(f"  -> {output_file}")


def generate_index(output_dir: Path):
    """Generate index file for all documentation."""
    md_files = list(output_dir.glob("*.md"))
    md_files = [f for f in md_files if f.name != "index.md"]
    
    index_content = ["# Code Documentation Index\n"]
    index_content.append("Automatically generated documentation from source code.\n")
    
    # Group by module
    modules = {}
    for md_file in md_files:
        module_name = md_file.stem.replace('_', '.')
        module_parts = module_name.split('.')
        
        if len(module_parts) > 1:
            category = module_parts[0]
            if category not in modules:
                modules[category] = []
            modules[category].append((module_name, md_file.name))
        else:
            if 'root' not in modules:
                modules['root'] = []
            modules['root'].append((module_name, md_file.name))
    
    # Generate index
    for category, files in sorted(modules.items()):
        if category == 'root':
            index_content.append("## Core Modules\n")
        else:
            index_content.append(f"## {category.title()}\n")
        
        for module_name, filename in sorted(files):
            display_name = module_name.replace('.', ' / ')
            index_content.append(f"- [{display_name}]({filename})")
        
        index_content.append("")
    
    # Write index
    index_file = output_dir / "index.md"
    with open(index_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(index_content))
    
    print(f"Generated index: {index_file}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Generate code documentation")
    parser.add_argument(
        "--src-dir", 
        type=Path, 
        default=Path("src"),
        help="Source directory to scan for Python files"
    )
    parser.add_argument(
        "--output-dir", 
        type=Path, 
        default=Path("docs/code"),
        help="Output directory for documentation"
    )
    
    args = parser.parse_args()
    
    if not args.src_dir.exists():
        print(f"Source directory {args.src_dir} does not exist!")
        sys.exit(1)
    
    print(f"Generating documentation from {args.src_dir} -> {args.output_dir}")
    
    # Generate module documentation
    generate_module_docs(args.src_dir, args.output_dir)
    
    # Generate index
    generate_index(args.output_dir)
    
    print("Documentation generation complete!")


if __name__ == "__main__":
    main()