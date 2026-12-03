import json
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from vector_store import SearchResults, VectorStore


class Tool(ABC):
    """Abstract base class for all tools"""

    @abstractmethod
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        pass

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Execute the tool with given parameters"""
        pass

    def _add_sources(self, sources: List[Dict[str, Any]]):
        """Append sources to last_sources, skipping ones already recorded this query"""
        for source in sources:
            if source not in self.last_sources:
                self.last_sources.append(source)


class CourseSearchTool(Tool):
    """Tool for searching course content with semantic course name matching"""

    def __init__(self, vector_store: VectorStore):
        self.store = vector_store
        self.last_sources = []  # Track sources from last search

    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        return {
            "name": "search_course_content",
            "description": "Search course materials with smart course name matching and lesson filtering",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for in the course content",
                    },
                    "course_name": {
                        "type": "string",
                        "description": "Course title (partial matches work, e.g. 'MCP', 'Introduction')",
                    },
                    "lesson_number": {
                        "type": "integer",
                        "description": "Specific lesson number to search within (e.g. 1, 2, 3)",
                    },
                },
                "required": ["query"],
            },
        }

    def execute(
        self,
        query: str,
        course_name: Optional[str] = None,
        lesson_number: Optional[int] = None,
    ) -> str:
        """
        Execute the search tool with given parameters.

        Args:
            query: What to search for
            course_name: Optional course filter
            lesson_number: Optional lesson filter

        Returns:
            Formatted search results or error message
        """

        # Use the vector store's unified search interface
        results = self.store.search(
            query=query, course_name=course_name, lesson_number=lesson_number
        )

        # Handle errors
        if results.error:
            return results.error

        # Handle empty results
        if results.is_empty():
            filter_info = ""
            if course_name:
                filter_info += f" in course '{course_name}'"
            if lesson_number:
                filter_info += f" in lesson {lesson_number}"
            return f"No relevant content found{filter_info}."

        # Format and return results
        return self._format_results(results)

    def _format_results(self, results: SearchResults) -> str:
        """Format search results with course and lesson context"""
        formatted = []
        sources = []  # Track sources for the UI: [{"text": ..., "link": ...}]
        seen = set()  # (course_title, lesson_num) pairs already added to sources

        for doc, meta in zip(results.documents, results.metadata):
            course_title = meta.get("course_title", "unknown")
            lesson_num = meta.get("lesson_number")

            # Build context header (sent to the model; contains no URLs)
            header = f"[{course_title}"
            if lesson_num is not None:
                header += f" - Lesson {lesson_num}"
            header += "]"

            # Track one source per lesson for the UI, with its link
            key = (course_title, lesson_num)
            if key not in seen:
                seen.add(key)
                text = course_title
                if lesson_num is not None:
                    text += f" - Lesson {lesson_num}"
                sources.append(
                    {
                        "text": text,
                        "link": self._get_source_link(course_title, lesson_num),
                    }
                )

            formatted.append(f"{header}\n{doc}")

        # Accumulate sources across calls in one query (a query may search twice);
        # ToolManager.reset_sources() clears them between queries.
        self._add_sources(sources)

        return "\n\n".join(formatted)

    def _get_source_link(
        self, course_title: str, lesson_num: Optional[int]
    ) -> Optional[str]:
        """Return the lesson video link, falling back to the course link"""
        link = None
        if lesson_num is not None:
            link = self.store.get_lesson_link(course_title, lesson_num)
        return link or self.store.get_course_link(course_title)


class CourseOutlineTool(Tool):
    """Tool for retrieving a course's outline (title, link, lesson list) from the course catalog"""

    def __init__(self, vector_store: VectorStore):
        self.store = vector_store
        self.last_sources = []  # Track sources from last lookup

    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Anthropic tool definition for this tool"""
        return {
            "name": "get_course_outline",
            "description": (
                "Get the complete outline of a course: its title, course link, and every "
                "lesson's number and title. Use for questions about a course's outline, "
                "structure, syllabus, or list of lessons."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "course_name": {
                        "type": "string",
                        "description": "Course title (partial matches work, e.g. 'MCP', 'Introduction')",
                    }
                },
                "required": ["course_name"],
            },
        }

    def execute(self, course_name: str) -> str:
        """
        Look up a course's outline in the course catalog.

        Args:
            course_name: Course title (fuzzy/partial match allowed)

        Returns:
            Formatted outline or error message
        """
        course_title = self.store._resolve_course_name(course_name)
        if not course_title:
            return f"No course found matching '{course_name}'"

        try:
            results = self.store.course_catalog.get(ids=[course_title])
            if not results or not results.get("metadatas"):
                return f"No outline found for course '{course_title}'"
            metadata = results["metadatas"][0]
            course_link = metadata.get("course_link")
            lessons = json.loads(metadata.get("lessons_json") or "[]")
        except Exception as e:
            return f"Error retrieving course outline: {str(e)}"

        lessons.sort(
            key=lambda lesson: (
                lesson.get("lesson_number")
                if lesson.get("lesson_number") is not None
                else -1
            )
        )

        lines = [
            f"Course Title: {course_title}",
            f"Course Link: {course_link or 'N/A'}",
            f"Lessons ({len(lessons)}):",
        ]
        for lesson in lessons:
            lines.append(
                f"- Lesson {lesson.get('lesson_number')}: {lesson.get('lesson_title')}"
            )

        # Expose the course as a clickable source in the UI (accumulated per query)
        self._add_sources([{"text": course_title, "link": course_link}])

        return "\n".join(lines)


class ToolManager:
    """Manages available tools for the AI"""

    def __init__(self):
        self.tools = {}

    def register_tool(self, tool: Tool):
        """Register any tool that implements the Tool interface"""
        tool_def = tool.get_tool_definition()
        tool_name = tool_def.get("name")
        if not tool_name:
            raise ValueError("Tool must have a 'name' in its definition")
        self.tools[tool_name] = tool

    def get_tool_definitions(self) -> list:
        """Get all tool definitions for Anthropic tool calling"""
        return [tool.get_tool_definition() for tool in self.tools.values()]

    def execute_tool(self, tool_name: str, **kwargs) -> str:
        """Execute a tool by name with given parameters"""
        if tool_name not in self.tools:
            return f"Tool '{tool_name}' not found"

        return self.tools[tool_name].execute(**kwargs)

    def get_last_sources(self) -> list:
        """Get the sources recorded by every tool since the last reset, de-duplicated"""
        sources = []
        for tool in self.tools.values():
            for source in getattr(tool, "last_sources", []):
                if source not in sources:
                    sources.append(source)
        return sources

    def reset_sources(self):
        """Reset sources from all tools that track sources"""
        for tool in self.tools.values():
            if hasattr(tool, "last_sources"):
                tool.last_sources = []
